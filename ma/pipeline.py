"""The decision tree, run step by step on a live camera or a video replayed as one.

  1 POSTURE   watch timing.posture_s (retry up to posture_max_tries windows if nobody / posture unknown)
              standing                           -> NORMAL
              sitting  -> 2 SUPPORT  unsupported -> NORMAL
                                     supported   -> 3 PROMPT
              lying                              -> 3 PROMPT
              nobody found in any window         -> NOT_TESTABLE
  3 PROMPT    play the prompt (speaker); the test in use is prompt.test (hand_move: ma/handmove.py, 2026-11-10)
  4 RESPONSE  until timing.response_s after the prompt ends; stops as soon as the hold is seen
              OBEYED                             -> NORMAL
  5 MOTION    timing.motion_s more (motion counted from the prompt start, motion.include_response)
              OBEYED late (<test>.accept_late)     -> NORMAL (flag late_response)
              movement / twitch                  -> ABNORMAL
              no movement                        -> ABSENT
              motion could not be judged         -> NOT_TESTABLE

Every step writes its own folder (ma/store.py) so each decision can be checked and re-run with other settings
(replay.py)."""
import platform
import threading
import time

import numpy as np

from pose_eval.posture import classify_track

from . import crossarms, support
from .audio import Prompt
from .config import dump, resolve
from .hands import Hands
from .motion import Motion
from .pose import PoseTracker
from .store import Casualty, write_json


def test_cfg(cfg):
    """Config section of the prompted test in use (prompt.test: raise_arm | cross_arms)."""
    return cfg[cfg["prompt"].get("test", "cross_arms")]


def needs_rtmw(cfg):
    return bool(cfg["hands"]["enabled"]) and any(crossarms.SOURCES[s][0] for s in test_cfg(cfg)["sources"])


def odd(n):
    n = max(1, int(round(n)))
    return n + (n % 2 == 0)


def posture_of(track, fps, cfg):
    """pose_eval/posture.py on a window; vote window kept at posture.vote_s seconds."""
    rules = {**(cfg["posture"].get("rules") or {}), "vote_window": odd(cfg["posture"]["vote_s"] * fps),
             "kp_conf": cfg["pose"]["kp_conf"]}
    res, per_frame = classify_track(track, rules)
    found = np.isfinite(track["boxes"][:, 0])
    res = {k: v for k, v in res.items() if k != "params"}
    res.update(target_frac=round(float(found.mean()), 3) if len(found) else 0.0, frames=int(len(found)),
               vote_window_frames=rules["vote_window"])
    return res, per_frame


class Models:
    """Loaded once, reused for every casualty."""

    def __init__(self, cfg, fps, log=print):
        self.cfg = cfg
        t0 = time.time()
        self.pose = PoseTracker(cfg["pose"], fps)
        self.hands = Hands(cfg["hands"], log) if needs_rtmw(cfg) else None
        # warm-up: the first GPU calls are slow (CUDA / TensorRT init, ~1 s) - do them now, not in a posture window
        dummy = np.zeros((720, 1280, 3), np.uint8)
        for _ in range(3):
            self.pose(dummy)
            if self.hands is not None:
                self.hands(dummy, [400, 100, 800, 700])
        self.pose.reset(fps)
        log(f"models loaded + warmed up in {time.time() - t0:.1f} s: pose {self.pose.weights} on {self.pose.device}"
            f"{'' if self.hands else ', no RTMW (hands off)'}")


class Session:
    def __init__(self, cfg, models, source, casualty_id, speaker=None, prompt_at=None, support_override=None,
                 gate=None, out_dir=None, events=None, lidar=None):
        """gate: optional callable; before the prompt the session keeps watching (tracking, baseline) until
        gate() is True - the combined triage pipeline uses it to wait until the verbal test has finished with the
        speaker and the microphones.  out_dir: exact output folder (default <save.root>/<id>__<time>).
        events: optional callable(name, t) told about the prompt start / response end (timeline).
        lidar: optional running ma.lidar_support feed (support.method lidar)."""
        self.cfg = cfg
        self.m = models
        self.src = source
        self.gate = gate
        self.events = events or (lambda name, t: None)
        self.fps = source.fps
        self.c = Casualty(resolve(cfg["save"]["root"]), casualty_id, exact_dir=out_dir)
        self.speaker = source.live if speaker is None else speaker
        self.prompt_at = prompt_at
        self.support_override = support_override
        self.lidar = lidar
        self.say_posture = True                     # False (teleops' casualty flow, 2026-10-23): the posture line is
        self.posture_line = None                    # kept here, printed by the caller once it knows a person is there
        self.frame_no = 0
        self.flags = []
        self.path = []
        self.timing = {}
        self.ms = dict(pose=[], hands=[], motion=[])
        self.motion = None
        self.test = cfg["prompt"].get("test", "cross_arms")
        self.tc = test_cfg(cfg)
        self.ca_sources = list(self.tc["sources"])
        if not needs_rtmw(cfg):
            dropped = [s for s in self.ca_sources if crossarms.SOURCES[s][0]]
            self.ca_sources = [s for s in self.ca_sources if not crossarms.SOURCES[s][0]]
            if dropped:
                self.flag(f"hands disabled: cross-arms sources {dropped} not used")
        self.ca_params = {s: crossarms.source_params(s, self.tc) for s in self.ca_sources}
        self.states = {s: [] for s in self.ca_sources}      # every frame from the session start
        self.last_t = 0.0
        self.ended = False
        self.pending = None
        self.open_recs = []
        self.on_frame = None                                # teleops casualty flow: fn(t, frame_no, frame, pose, states)
        self.rounds = []                                    # teleops casualty flow: one entry per motor round
        models.pose.reset(self.fps)

    # ------------------------------------------------------------------ helpers
    def flag(self, f):
        self.flags.append(f)
        self.c.log(f"FLAG {f}")

    def _hand_prompt(self, t_cmd, speech_s):
        """Hand-movement test (prompt.test hand_move, ma/handmove.py) at a prompt's start, in the judging thread,
        before its first frame: the hand's rest position = the frames before the FIRST prompt (one tracker per
        casualty; a 2nd round keeps it), and a hand counts only from obey_before_end_s before the speech ends.
        Nothing for the other tests."""
        for p in self.ca_params.values():
            tr = p.get("tracker")
            if tr is None:
                continue
            if tr.base is None:
                tr.freeze()
            tr.not_counted_between(t_cmd, t_cmd + max(0.0, float(speech_s) - float(tr.p["obey_before_end_s"])))

    def _hand_summary(self, result):
        """The hand-movement test's numbers (largest movement, thresholds, the times not counted) -> result."""
        tr = next((p["tracker"] for p in self.ca_params.values() if "tracker" in p), None)
        if tr is not None:
            result["hand_move"] = tr.summary()

    def next_frame(self):
        r = self.src.read()
        if r is None:
            self.ended = True
            return None
        self.last_t = r[0]
        return r

    def process(self, t, frame, rec, hands_on, motion_on):
        """Pose (+ RTMW hands, + motion) on one frame; cross-arms states for every source; record it."""
        pose = self.m.pose(frame)
        self.ms["pose"].append(pose["ms"])
        mrow = None
        if motion_on and self.motion is not None:             # queued first: overlaps the RTMW call below
            mrow = self.motion.update(frame, pose)
        hands = None
        hc = self.cfg["hands"]
        if hands_on and self.m.hands is not None and pose["box"] is not None and \
                self.frame_no % max(1, int(hc["every_n"])) == 0:
            hands = self.m.hands(frame, pose["raw_box"])
            self.ms["hands"].append(hands["ms"])
        st = {}
        for s in self.ca_sources:
            if crossarms.SOURCES[s][0] and int(hc["every_n"]) > 1 and self.frame_no % int(hc["every_n"]):
                continue                                     # RTMW not run on this frame
            st[s] = crossarms.state_for(s, self.ca_params[s], pose, hands, t)["state"] \
                if (hands is not None or not crossarms.SOURCES[s][0]) else "UNKNOWN"
            self.states[s].append(st[s])
        rec.add(t, self.frame_no, frame, pose, hands, st, mrow)
        if self.on_frame is not None:                         # teleops casualty flow: the trauma frames
            try:
                self.on_frame(t, self.frame_no, frame, pose, st)
            except Exception as e:                            # never stops the motor task
                self.c.log(f"on_frame failed: {e!r}", echo=False)
        self.frame_no += 1
        return pose

    def ca_verdict(self, i_cmd, i_deadline):
        """Per-source + combined cross-arms verdict over everything seen so far (frame indices of the session)."""
        n = max(1, int(self.cfg["hands"]["every_n"]))
        per = {}
        for s in self.ca_sources:
            k = n if crossarms.SOURCES[s][0] else 1
            to = (lambda i: (i + k - 1) // k) if k > 1 else (lambda i: i)
            per[s] = crossarms.verdict(self.states[s], self.fps / k, to(i_cmd),
                                       self.ca_params[s], None if i_deadline is None else to(i_deadline))
        v, by = crossarms.combine(per)
        late = v == "OBEYED" and all(per[s]["late"] for s in by)
        return dict(verdict=v, decided_by=by, late=late, per_source=per)

    def new_motion(self):
        mc = self.cfg["motion"]
        params = dict(mc.get("params") or {})
        tuned = {float(k): v for k, v in (mc.get("thresholds_by_fps") or {}).items()}
        hit = [f for f in tuned if abs(f - self.fps) < 0.5]
        if hit and "thr_px" not in params:
            params["thr_px"] = {int(k): float(v) for k, v in tuned[hit[0]].items()}
        elif not hit and "thr_px" not in params:
            msg = f"motion thresholds not measured at {self.fps:.1f} fps (interpolated; tools/tune_fps.py)"
            if msg not in self.flags:                    # (teleops casualty flow: a detector per round, said once)
                self.flag(msg)
        m = Motion(self.fps, params, fast=bool(mc.get("fast", False)), threaded=bool(mc.get("threaded", True)),
                   parallel=bool(mc.get("parallel", True)))
        if set(m.p["thr_px"]) != set(m.p["ks"]):
            raise ValueError(f"motion thresholds {m.p['thr_px']} do not match the baselines {m.p['ks']} at "
                             f"{self.fps:.1f} fps")
        return m

    def finish(self, result, reason):
        self.result, self.reason = result, reason
        self.c.log(f"RESULT {result}: {reason}")
        return result

    # ------------------------------------------------------------------ steps
    def step_posture(self):
        cfg = self.cfg
        rec = self.c.step("01_posture", self.fps, cfg["save"]["raw_video"])
        self.rec_posture = rec
        tries, start = [], 0
        hands_on = needs_rtmw(cfg)                            # baseline for the cross-arms test
        t_begin = None
        accepted = None
        for k in range(int(cfg["timing"]["posture_max_tries"])):
            t_end = None
            a = len(rec)
            while True:
                r = self.pending or self.next_frame()
                self.pending = None
                if r is None:
                    break
                t, frame = r
                if t_begin is None:
                    t_begin = t
                if t_end is None:
                    t_end = t + cfg["timing"]["posture_s"]
                if t >= t_end - 1e-6:
                    self.pending = r                          # first frame of the next step
                    break
                self.process(t, frame, rec, hands_on, False)
            if len(rec) == a:
                break
            res, _ = posture_of(rec.track(a), self.fps, cfg)
            res.update(window=k + 1, t_start=round(rec.rows[a]["t"], 2), t_end=round(rec.rows[-1]["t"], 2))
            tries.append(res)
            self.c.log(f"posture window {k + 1}: {res['posture']} (conf {res['confidence']}, target in "
                       f"{res['target_frac']:.0%} of {res['frames']} frames)")
            if res["posture"] != "unknown" and res["target_frac"] >= cfg["posture"]["min_target_frac"]:
                accepted = (a, res)
                self._say_posture(f"Posture: {res['posture']}")
                break
            if self.ended:
                break
        self.timing["posture"] = dict(t_start=t_begin, t_end=self.last_t)
        if self.src.live and len(rec) > 5:                    # measured rate -> even spacing for motion
            dt = np.diff([r["t"] for r in rec.rows])
            got = 1.0 / float(np.median(dt))
            if getattr(self.src, "buffered", False):         # a buffered feed: what the inference keeps up with
                got = min(got, self.src.rate() or got)
            if got < 0.95 * self.fps:
                new = self.src.set_fps(max(1.0, 0.9 * got))
                self.flag(f"device keeps only {got:.1f} fps; processing rate lowered {self.fps:.1f} -> {new:.1f}")
                self.fps = new
                self.m.pose.lock.lost_frames = self.cfg["pose"]["lost_timeout_s"] * new
                self.m.pose.lock.hold_frames = self.cfg["pose"]["switch_hold_s"] * new
            if self.fps < cfg["processing"]["min_fps"]:
                self.flag(f"processing at {self.fps:.1f} fps < min_fps {cfg['processing']['min_fps']} "
                          "(motion test less sensitive)")
        out = dict(windows=tries, posture_s=cfg["timing"]["posture_s"], fps=self.fps)
        found_any = any(r["pose"]["box"] is not None for r in rec.rows)
        if not rec.rows or not found_any:
            out.update(posture="none", branch=None, decided_on="no person in any window")
            rec.result(out)
            rec.close()
            return None, out
        if accepted is None:                                  # all windows weak: use everything seen
            res, _ = posture_of(rec.track(), self.fps, cfg)
            a = 0
            self.flag(f"posture uncertain after {len(tries)} window(s): all frames -> {res['posture']} "
                      f"(target in {res['target_frac']:.0%})")
            self._say_posture(f"Posture: {res['posture']} (uncertain)")
            accepted = (0, res)
        a, res = accepted
        branch = res["posture"]
        if branch == "unknown":
            branch = cfg["posture"]["unknown_branch"]
            self.flag(f"posture unknown -> {branch} branch")
        self.decision_window = (a, len(rec))
        out.update(posture=res["posture"], branch=branch, decision=res,
                   decided_on=f"frames {a}..{len(rec) - 1} of this step")
        rec.result(out)
        return branch, out

    def step_support(self):
        cfg = self.cfg
        a, b = self.decision_window
        track = self.rec_posture.track(a, b)
        sc = dict(cfg["support"])
        if self.support_override:
            res = dict(method="override", support=self.support_override, decided_by="command line --support")
        else:
            res = support.decide(track, sc, cfg["pose"]["kp_conf"], lidar=self.lidar)
        res["frames"] = f"01_posture frames {a}..{b - 1}"
        folder = self.c.dir / "02_support"
        folder.mkdir(exist_ok=True)
        write_json(folder / "result.json", res)
        self.c.log(f"support: {res['support']} ({res.get('decided_by')}, score {res.get('score')})")
        return res

    def wait_until(self, t_target, rec):
        """File mode with --prompt-at: keep watching (pose + hands, baseline) until the prompt time."""
        while not self.ended:
            r = self.pending or self.next_frame()
            self.pending = None
            if r is None:
                return
            if r[0] >= t_target - 1e-6:
                self.pending = r
                return
            self.process(r[0], r[1], rec, needs_rtmw(self.cfg), False)

    def step_prompt_response(self):
        """Steps 3 + 4.  Returns the cross-arms result dict."""
        cfg = self.cfg
        pc = cfg["prompt"]
        rec3 = None
        if self.prompt_at is not None and not self.src.live:
            t_next = self.pending[0] if self.pending else self.last_t      # time of the next unprocessed frame
            if self.prompt_at > t_next + 1e-6:
                rec3 = self.c.step("03_prompt", self.fps, cfg["save"]["raw_video"])
                self.wait_until(self.prompt_at, rec3)
            elif self.prompt_at < t_next - 0.5 / self.fps:
                self.flag(f"--prompt-at {self.prompt_at} s is before the end of the posture step "
                          f"({t_next:.2f} s): prompt starts now")
        if self.gate is not None and not self.gate():
            t_w = self.pending[0] if self.pending else self.last_t
            self.c.log("waiting for the verbal test to free the speaker / microphones")
            rec3 = rec3 or self.c.step("03_prompt", self.fps, bool(cfg["save"].get("wait_video", False)))
            stride = max(1, int(cfg["processing"].get("wait_stride", 1)))
            k = 0
            while not self.ended and not self.gate():
                r = self.pending or self.next_frame()
                self.pending = None
                if r is None:
                    break
                k += 1
                if (k - 1) % stride:          # only tracking while waiting: leave the GPU to the verbal models
                    continue
                self.process(r[0], r[1], rec3, needs_rtmw(cfg), False)
            self.timing["wait_for_verbal"] = dict(t_start=t_w, t_end=self.last_t)
            if self.ended:
                self.flag(f"video / camera ended while waiting for the verbal test ({self.last_t - t_w:.1f} s waited)")
            else:
                self.c.log(f"speaker / microphones free after {self.last_t - t_w:.1f} s of waiting")
        if self.src.live and getattr(self.src, "buffered", False):
            return self._prompt_response_buffered(rec3)
        i_cmd = self.frame_no                                  # first frame of the response
        # the motion detector starts with the prompt (motion.include_response) - fps may have been lowered
        if cfg["motion"]["include_response"]:
            self.motion = self.new_motion()
            self.i_motion = i_cmd
        rec = self.c.step("04_response", self.fps, cfg["save"]["raw_video"])
        attempts = []
        play_audio = bool(self.speaker)          # live default True; False = test without a speaker
        result = None
        for att in range(int(pc["attempts"])):
            prompt = Prompt(resolve(self.tc["audio"]), pc["player"], enabled=play_audio)
            r = self.pending or self.next_frame()
            self.pending = None
            if r is None:
                break
            t_cmd = r[0] if not self.src.live else self.src.now()
            started = prompt.start()
            self.events(f"motor_prompt_{att + 1}_start", t_cmd)
            a = dict(attempt=att + 1, t_cmd=round(t_cmd, 3), audio=str(prompt.path),
                     audio_s=round(prompt.duration, 3), player=prompt.cmd, started=started)
            if play_audio and not started:
                self.flag(f"prompt NOT played (player {prompt.cmd}, {prompt.error}) - nobody heard the command")
            self.c.log(f"prompt {att + 1} at t={t_cmd:.2f} s ({'played' if started else 'not played'}, "
                       f"{prompt.duration:.1f} s)")
            t_audio_end = t_cmd + prompt.duration
            self._hand_prompt(t_cmd, prompt.duration if started else float(pc.get("placeholder_s", 5.0)))
            deadline = t_audio_end + cfg["timing"]["response_s"]
            i_deadline = None
            while r is not None:
                t, frame = r
                if self.src.live and not prompt.finished() and t >= t_audio_end:   # player slower than the file
                    t_audio_end = min(t, t_cmd + prompt.duration + 3.0)
                    deadline = t_audio_end + cfg["timing"]["response_s"]
                if t > deadline + 1e-6:
                    self.pending = r
                    break
                self.process(t, frame, rec, needs_rtmw(cfg), True)
                i_deadline = self.frame_no - 1
                result = self.ca_verdict(i_cmd, None)
                if result["verdict"] == "OBEYED":
                    break
                r = self.next_frame()
            if r is None:
                self.flag(f"video ended during the response window (at {self.last_t:.2f} s, deadline "
                          f"{deadline:.2f} s)")
            res = prompt.result()
            if play_audio and started and res.get("returncode") not in (None, 0):
                self.flag(f"prompt NOT played (player {prompt.cmd}: {res.get('error')}) - nobody heard the command")
            a.update(t_audio_end=round(t_audio_end, 3), deadline=round(deadline, 3), **res)
            attempts.append(a)
            self.response_deadline_frame = i_deadline
            if result is not None and result["verdict"] == "OBEYED":
                prompt.stop()
                break
            if self.ended:
                break
        self.i_cmd = i_cmd
        if result is None:
            result = self.ca_verdict(i_cmd, None)
        folder3 = self.c.dir / "03_prompt"
        folder3.mkdir(exist_ok=True)
        write_json(folder3 / "result.json", dict(attempts=attempts, speaker=play_audio,
                                                 waited_for_prompt_at=self.prompt_at))
        if rec3 is not None:
            rec3.close()
        self.timing["prompt_response"] = dict(t_start=attempts[0]["t_cmd"] if attempts else None, t_end=self.last_t)
        result.update(response_s=cfg["timing"]["response_s"], frames=len(rec), i_cmd=i_cmd,
                      test=self.test, hold_s=self.tc["hold_s"], sources=self.ca_sources)
        self._hand_summary(result)
        if result["verdict"] == "OBEYED" and self.motion is not None:
            self.motion.cancel()              # decided: the queued motion work is not needed
        rec.result(result)
        self.open_recs.append(rec)            # closed (track.npz written) at the end: closing now would wait for
                                              # the motion thread and the camera frames meanwhile would be lost
        self.c.log(f"response: {result['verdict']} (by {result['decided_by']})")
        return result

    def _prompt_response_buffered(self, rec3):
        """Steps 3 + 4 on a BUFFERED live feed (teleops FeedSource: every frame kept, the inference runs behind
        real time). The prompts go by the clock in a thread: prompt 1 -> response_s to act (a countdown) ->
        prompt 2 at once, while the frames are judged here, in order. OBEYED (in any window) stops the prompts
        at once: a 2nd prompt / countdown already running is cut short."""
        cfg, pc = self.cfg, self.cfg["prompt"]
        play_audio = bool(self.speaker)
        n_att = int(pc["attempts"])
        resp_s = float(cfg["timing"]["response_s"])
        text = self.tc.get("text")
        halt = threading.Event()                          # obeyed, or the feed ended: no more prompts
        windows, attempts, lock = [], [], threading.Lock()   # windows: [t_cmd, deadline] per prompt

        def say(msg):
            print(f"[motor] {msg}", flush=True)

        def count(sec, label, end_text):
            try:
                import countdown                          # teleops: drawn in place by colorize.py
                countdown.countdown(sec, label, tag="motor", stop=halt, end_text=end_text, stopped_text="Stopped")
            except ImportError:
                halt.wait(sec)

        def controller():
            try:
                for att in range(n_att):
                    if halt.is_set():
                        break
                    prompt = Prompt(resolve(self.tc["audio"]), pc["player"], enabled=play_audio)
                    t_cmd = self.src.now()
                    started = prompt.start()
                    self.events(f"motor_prompt_{att + 1}_start", t_cmd)
                    say(f'Prompt {att + 1}: "{text}"' if text else f"Prompt {att + 1}")
                    if play_audio and not started:
                        self.flag(f"prompt NOT played (player {prompt.cmd}, {prompt.error}) - nobody heard the command")
                    self.c.log(f"prompt {att + 1} at t={t_cmd:.2f} s ({'played' if started else 'not played'}, "
                               f"{prompt.duration:.1f} s)", echo=False)
                    a = dict(attempt=att + 1, t_cmd=round(t_cmd, 3), audio=str(prompt.path),
                             audio_s=round(prompt.duration, 3), player=prompt.cmd, started=started)
                    with lock:                            # [t_cmd, deadline, speech s (hand test)]
                        windows.append([t_cmd, None, prompt.duration if started else float(pc.get("placeholder_s", 5.0))])
                    if started:                           # the speaker says it (<= 3 s slower than the file)
                        t_max = time.monotonic() + prompt.duration + 3.0
                        while not prompt.finished() and time.monotonic() < t_max and not halt.is_set():
                            time.sleep(0.02)
                        if play_audio and not halt.is_set() and prompt.proc.poll() not in (None, 0):
                            say(f"!! Prompt {att + 1} NOT played (the speaker) - nobody heard the command")
                            self.flag(f"prompt NOT played (player {prompt.cmd} exit {prompt.proc.poll()}) - nobody "
                                      "heard the command")
                    elif not halt.is_set():               # no speaker: 'Act in x' stands in for the speech
                        count(float(pc.get("placeholder_s", 5.0)), "Act in", "Act now")
                    t_audio_end = self.src.now()
                    with lock:
                        windows[-1][1] = t_audio_end + resp_s
                    if not halt.is_set():                 # the time to act, judged on the camera frames
                        count(resp_s, "Acting", "Time up")
                    if halt.is_set():
                        prompt.stop()
                    a.update(t_audio_end=round(t_audio_end, 3), deadline=round(t_audio_end + resp_s, 3),
                             **prompt.result())
                    attempts.append(a)
            finally:
                with lock:
                    windows.append(None)                  # the end marker: no more prompts
        th = threading.Thread(target=controller, name="motor-prompts", daemon=True)
        th.start()
        while True:
            with lock:
                if windows:
                    break
            time.sleep(0.005)
        t_cmd1 = windows[0][0] if windows[0] is not None else self.src.now()
        # the frames from before the prompt (inference backlog): still watched, not part of the response
        rec_pre = rec3 or self.c.step("03_prompt", self.fps, bool(cfg["save"].get("wait_video", False)))
        while not self.ended:
            r = self.pending or self.next_frame()
            self.pending = None
            if r is None:
                break
            if r[0] >= t_cmd1 - 1e-6:
                self.pending = r
                break
            self.process(r[0], r[1], rec_pre, needs_rtmw(cfg), False)
        hand_n = 0                                        # prompts already told to the hand test

        def hand_windows():
            nonlocal hand_n
            with lock:
                ws = [w for w in windows if w is not None]
            for w in ws[hand_n:]:
                self._hand_prompt(w[0], w[2])
            hand_n = len(ws)
        hand_windows()
        i_cmd = self.frame_no
        if cfg["motion"]["include_response"]:
            self.motion = self.new_motion()
            self.i_motion = i_cmd
        rec = self.c.step("04_response", self.fps, cfg["save"]["raw_video"])
        result, i_deadline, judged = None, None, 0        # judged: windows already reported

        def window_of(t):
            with lock:
                ws = [w for w in windows if w is not None]
            return next((k + 1 for k, w in enumerate(ws) if w[1] is None or t <= w[1] + 1e-6), len(ws))
        while True:
            r = self.pending or self.next_frame()
            self.pending = None
            if r is None:
                self.flag(f"camera feed ended during the response (at {self.last_t:.2f} s)")
                break
            t, frame = r
            with lock:
                ws = [w for w in windows if w is not None]
                over = windows[-1] is None and ws and t > ws[-1][1] + 1e-6
            while judged < len(ws) and ws[judged][1] is not None and t > ws[judged][1] + 1e-6:
                judged += 1                               # the inference has passed this window's end
                say(f"Attempt {judged}: not obeyed")
            if over:
                self.pending = r
                break
            hand_windows()                                # a 2nd prompt started: its span not counted
            self.process(t, frame, rec, needs_rtmw(cfg), True)
            i_deadline = self.frame_no - 1
            result = self.ca_verdict(i_cmd, None)
            if result["verdict"] == "OBEYED":
                k = window_of(t)
                halt.set()
                with lock:
                    later = len([w for w in windows if w is not None]) > k
                say(f"Attempt {k}: obeyed" + (f" - prompt {k + 1} stopped" if later else ""))
                break
        halt.set()
        th.join()
        if cfg["motion"].get("window", "response") == "response" and hasattr(self.src, "pause"):
            self.src.pause()                              # the response is judged: no more frames needed
        self.response_deadline_frame = i_deadline
        self.i_cmd = i_cmd
        if result is None:
            result = self.ca_verdict(i_cmd, None)
        folder3 = self.c.dir / "03_prompt"
        folder3.mkdir(exist_ok=True)
        write_json(folder3 / "result.json", dict(attempts=attempts, speaker=play_audio, buffered=True,
                                                 waited_for_prompt_at=self.prompt_at))
        rec_pre.close()
        self.timing["prompt_response"] = dict(t_start=attempts[0]["t_cmd"] if attempts else None, t_end=self.last_t)
        result.update(response_s=resp_s, frames=len(rec), i_cmd=i_cmd,
                      test=self.test, hold_s=self.tc["hold_s"], sources=self.ca_sources)
        self._hand_summary(result)
        if result["verdict"] == "OBEYED" and self.motion is not None:
            self.motion.cancel()
        rec.result(result)
        self.open_recs.append(rec)
        self.c.log(f"response: {result['verdict']} (by {result['decided_by']})")
        return result

    def step_motion(self):
        cfg = self.cfg
        if cfg["motion"].get("window", "response") == "response" and self.motion is not None:
            return self.step_motion_on_response()
        if self.motion is None:                              # include_response off: start counting now
            self.motion = self.new_motion()
            self.i_motion = self.frame_no
        i0 = self.motion.n_frames          # frames handed to the detector so far (no waiting: the motion thread
                                           # may lag behind; waiting here would skip camera frames)
        rec = self.c.step("05_motion", self.fps, cfg["save"]["raw_video"])
        t_end = None
        r = self.pending or self.next_frame()
        self.pending = None
        t_start = r[0] if r else self.last_t
        while r is not None:
            t, frame = r
            if t_end is None:
                t_end = t + cfg["timing"]["motion_s"]
            if t >= t_end - 1e-6:
                break
            self.process(t, frame, rec, needs_rtmw(cfg) and self.tc["accept_late"], True)
            r = self.next_frame()
        if r is None:
            self.flag(f"video ended during the motion window ({self.last_t - t_start:.2f} of "
                      f"{cfg['timing']['motion_s']} s watched)")
        self.timing["motion"] = dict(t_start=t_start, t_end=self.last_t)
        ca = self.ca_verdict(self.i_cmd, self.response_deadline_frame) if self.tc["accept_late"] else None
        whole = self.motion.summary(0)
        own = self.motion.summary(i0)
        res = dict(motion=whole, motion_window_only=own, counted_from="prompt start" if
                   cfg["motion"]["include_response"] else "motion window start",
                   motion_s=cfg["timing"]["motion_s"], params={k: (v if not isinstance(v, dict) else
                                                                   {str(a): b for a, b in v.items()})
                                                               for k, v in self.motion.p.items()},
                   late_response=ca)
        rec.result(res)
        rec.close()
        self.c.log(f"motion: moving={whole['moving']} peak {whole['peak_score']} ({whole['peak_joint']}), "
                   f"judged {whole['judged_frac']:.0%}")
        return res

    def step_motion_on_response(self):
        """motion.window = response: no extra recording - the movement test is run on the frames of the response
        video (prompt start -> response deadline) that were already watched."""
        cfg = self.cfg
        whole = self.motion.summary(0)                       # waits for the motion thread (nothing left to watch)
        res = dict(motion=whole, counted_from="prompt start", window="response video (04_response/frames.avi)",
                   frames=whole["frames"], params={k: (v if not isinstance(v, dict) else
                                                       {str(a): b for a, b in v.items()})
                                                   for k, v in self.motion.p.items()},
                   late_response=None)
        folder = self.c.dir / "05_motion"
        folder.mkdir(exist_ok=True)
        write_json(folder / "result.json", res)
        self.timing["motion"] = dict(on="04_response frames", frames=whole["frames"])
        self.c.log(f"motion (on the response video): moving={whole['moving']} peak {whole['peak_score']} "
                   f"({whole['peak_joint']}), judged {whole['judged_frac']:.0%}")
        return res

    # ------------------------------------------------------------------ teleops: the casualty flow, step by step
    # teleops 2026-10-21 (CASUALTY_FLOW_PLAN.md): the flow (teleops casualty_flow.py) calls the steps itself -
    # posture, each motor round when it is the motor's turn on the speaker, the movement check, the verdict -
    # instead of the one blocking run() below (the old order, teleops --verbal-first). Live buffered feed only
    # (teleops FeedSource: pause() between the rounds, resume() before the next).
    def flow_begin(self):
        self.pending = None
        self.result, self.reason = None, None
        self.t_wall = time.time()
        self.steps, self.rounds = {}, []
        (self.c.dir / "config_used.yaml").write_text(dump(self.cfg))
        self.c.log(f"start (casualty flow): source {getattr(self.src, 'path', 'camera')} at {self.fps:.2f} fps "
                   f"({'live' if self.src.live else 'file'})")

    def _say_posture(self, line):
        """The posture line: printed now, or kept for the caller (say_posture False)."""
        self.posture_line = line
        if self.say_posture:
            print(f"[motor] {line}", flush=True)

    def flow_posture(self):
        """Step 1 (+ 2, the support check, when sitting). -> (branch, support result or None); branch None = nobody
        found in any window."""
        branch, self.steps["posture"] = self.step_posture()
        self.path.append(f"posture={self.steps['posture']['posture']}")
        sup = None
        if branch == "sitting":
            self.steps["support"] = sup = self.step_support()
            self.path.append(f"support={sup['support']}")
        return branch, sup

    def flow_round(self, n, on_prompt_end=None):
        """Motor round n: prompt n plays NOW, and its response window (timing.response_s after the speech ends) is
        judged here, frame by frame, until the hold is seen or the window is over. on_prompt_end(t) (time.monotonic())
        is called from the prompt's thread the moment the speech is over: the flow times its next prompt from it. Each
        round has its own movement detector (the rounds are seconds apart: no baseline may span the gap).
        -> the round's verdict (ca_verdict over this round's frames + its times)."""
        cfg, pc = self.cfg, self.cfg["prompt"]
        play_audio = bool(self.speaker)
        resp_s = float(cfg["timing"]["response_s"])
        text = self.tc.get("text")
        halt = threading.Event()                          # the response is judged (obeyed / feed ended): stop
        win, lock, att = {}, threading.Lock(), {}
        if hasattr(self.src, "resume"):
            self.src.resume()                             # frames again (paused since the posture / the last round)

        def controller():
            prompt = None
            try:
                prompt = Prompt(resolve(self.tc["audio"]), pc["player"], enabled=play_audio)
                t_cmd = self.src.now()
                started = prompt.start()
                self.events(f"motor_prompt_{n}_start", t_cmd)
                print(f'[motor] Prompt {n}: "{text}"' if text else f"[motor] Prompt {n}", flush=True)
                if play_audio and not started:
                    self.flag(f"prompt NOT played (player {prompt.cmd}, {prompt.error}) - nobody heard the command")
                self.c.log(f"prompt {n} at t={t_cmd:.2f} s ({'played' if started else 'not played'}, "
                           f"{prompt.duration:.1f} s)", echo=False)
                att.update(attempt=n, t_cmd=round(t_cmd, 3), audio=str(prompt.path), audio_s=round(prompt.duration, 3),
                           player=prompt.cmd, started=started)
                with lock:
                    win["t_cmd"] = t_cmd
                if started:                               # the speaker says it (<= 3 s slower than the file)
                    t_max = time.monotonic() + prompt.duration + 3.0
                    while not prompt.finished() and time.monotonic() < t_max and not halt.is_set():
                        time.sleep(0.02)
                elif not halt.is_set():                   # no speaker: 'Act in x' stands in for the speech
                    try:
                        import countdown                  # teleops: drawn in place by colorize.py
                        countdown.countdown(float(pc.get("placeholder_s", 5.0)), "Act in", tag="motor", stop=halt,
                                            end_text="Act now", stopped_text="Stopped")
                    except ImportError:
                        halt.wait(float(pc.get("placeholder_s", 5.0)))
                t_end = self.src.now()
                with lock:
                    win["deadline"] = t_end + resp_s
                self.events(f"motor_prompt_{n}_end", t_end)
                att.update(t_audio_end=round(t_end, 3), deadline=round(t_end + resp_s, 3))
                if on_prompt_end is not None:
                    on_prompt_end(time.monotonic())
                halt.wait(resp_s)                         # the response window (judged on the frames, below)
            except Exception as e:                        # never leaves the judging loop waiting
                self.flag(f"motor prompt {n}: {e!r}")
            finally:
                with lock:
                    now = self.src.now()
                    win.setdefault("t_cmd", now)
                    win.setdefault("deadline", now)       # an error: the window ends now
                if prompt is not None:
                    if halt.is_set():
                        prompt.stop()
                    att.update(**prompt.result())
        th = threading.Thread(target=controller, name=f"motor-prompt-{n}", daemon=True)
        th.start()
        while True:
            with lock:
                if "t_cmd" in win:
                    break
            time.sleep(0.005)
        t_cmd = win["t_cmd"]
        tag = "" if n == 1 else f"_{n}"
        rec_pre = self.c.step(f"03_prompt{tag}", self.fps, bool(cfg["save"].get("wait_video", False)))
        while not self.ended:                             # frames from before the prompt: watched, not the response
            r = self.pending or self.next_frame()
            self.pending = None
            if r is None:
                break
            if r[0] >= t_cmd - 1e-6:
                self.pending = r
                break
            self.process(r[0], r[1], rec_pre, needs_rtmw(cfg), False)
        self._hand_prompt(t_cmd, att.get("audio_s", 0.0) if att.get("started") else float(pc.get("placeholder_s", 5.0)))
        i_cmd = self.frame_no
        motion = self.new_motion() if cfg["motion"]["include_response"] else None
        self.motion = motion                              # process() feeds this round's detector
        rec = self.c.step(f"04_response{tag}", self.fps, cfg["save"]["raw_video"])
        result, why = None, "window over"
        while True:
            r = self.pending or self.next_frame()
            self.pending = None
            if r is None:
                self.flag(f"camera feed ended during response {n} (at {self.last_t:.2f} s)")
                why = "camera feed ended"
                break
            t, frame = r
            with lock:
                dl = win.get("deadline")
            if dl is not None and t > dl + 1e-6:
                break                                     # past the window: this frame is not needed
            self.process(t, frame, rec, needs_rtmw(cfg), True)
            result = self.ca_verdict(i_cmd, None)
            if result["verdict"] == "OBEYED":
                why = "obeyed"
                break
        halt.set()
        th.join()
        if hasattr(self.src, "pause"):
            self.src.pause()                              # nothing more to judge until the next round
        if result is None:
            result = self.ca_verdict(i_cmd, None)
        print(f"[motor] Attempt {n}: {result['verdict'].lower().replace('_', ' ')}", flush=True)
        folder3 = self.c.dir / f"03_prompt{tag}"
        folder3.mkdir(exist_ok=True)
        write_json(folder3 / "result.json", dict(attempts=[att], speaker=play_audio, buffered=True, round=n))
        rec_pre.close()
        self.timing[f"round_{n}"] = dict(t_start=t_cmd, t_end=self.last_t)
        result.update(round=n, response_s=resp_s, frames=len(rec), i_cmd=i_cmd, test=self.test, hold_s=self.tc["hold_s"],
                      sources=self.ca_sources, ended_by=why, t_cmd=round(t_cmd, 3),
                      deadline=round(win["deadline"], 3))
        self._hand_summary(result)
        if result["verdict"] == "OBEYED" and motion is not None:
            motion.cancel()                               # decided: its queued frames are not needed
        rec.result(result)
        self.open_recs.append(rec)                        # closed at the verdict (track.npz waits for the motion rows)
        self.rounds.append(dict(n=n, i_cmd=i_cmd, motion=motion, result=result))
        self.steps[f"response_{n}"] = result
        self.path.append(f"{self.test}_{n}={result['verdict']}")
        self.c.log(f"response {n}: {result['verdict']} (by {result['decided_by']})")
        return result

    def flow_movement(self, grace_s=2.0):
        """The movement check when no round was obeyed: every round's detector, judged grace_s from NOW (the last
        response window just ended) on the frames it has checked by then; the ones still queued are dropped
        (CASUALTY_FLOW_PLAN.md rule 4). -> the step's result ({"motion": the combined summary, ...})."""
        deadline = time.monotonic() + grace_s
        parts = []
        for rd in self.rounds:
            m = rd["motion"]
            if m is None:
                continue
            handed = m.n_frames
            _, dropped = m.settle(deadline)
            s = m.summary(0)
            parts.append(dict(round=rd["n"], handed=handed, dropped=dropped, **s))
        frames = sum(p["frames"] for p in parts)
        best = max(parts, key=lambda p: p["peak_score"]) if parts else {}
        det = next((rd["motion"] for rd in self.rounds if rd["motion"] is not None), None)
        whole = dict(moving=any(p["moving"] for p in parts),
                     judged_frac=round(sum(p["judged_frac"] * p["frames"] for p in parts) / frames, 3) if frames else 0.0,
                     frames=frames, handed=sum(p["handed"] for p in parts), dropped=sum(p["dropped"] for p in parts),
                     peak_score=best.get("peak_score", 0.0), peak_joint=best.get("peak_joint", ""),
                     peak_round=best.get("round"), rounds=parts)
        res = dict(motion=whole, counted_from="each prompt's start", window="the response videos (04_response*)",
                   judged=f"{grace_s:g} s after the last response window, on the frames checked by then",
                   params={k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()})
                           for k, v in (det.p.items() if det is not None else {})},
                   late_response=None)
        folder = self.c.dir / "05_motion"
        folder.mkdir(exist_ok=True)
        write_json(folder / "result.json", res)
        self.timing["motion"] = dict(on="04_response frames", frames=frames, dropped=whole["dropped"])
        self.steps["motion"] = res
        self.c.log(f"motion (the response videos): moving={whole['moving']} peak {whole['peak_score']} "
                   f"({whole['peak_joint']}), judged {whole['judged_frac']:.0%} of {frames} checked frames "
                   f"({whole['dropped']} not checked in time, dropped)")
        return res

    def flow_decide(self, result, reason):
        """The motor verdict: every round's detector stopped (its queue dropped) and closed, the recordings closed,
        decision.json written (as run() does). -> its dict."""
        ms = []
        for rd in self.rounds:
            m = rd["motion"]
            if m is None:
                continue
            m.cancel()
            try:
                m.close()
            except Exception as e:
                self.flags.append(f"motion worker error: {e!r}")
            ms += list(m.ms)
        self.motion = None
        self.ms["motion"] = ms
        return self._decide(result, reason, self.steps, self.t_wall)

    # ------------------------------------------------------------------ the tree
    def run(self):
        cfg = self.cfg
        self.pending = None
        self.result, self.reason = None, None
        t_wall = time.time()
        (self.c.dir / "config_used.yaml").write_text(dump(cfg))
        self.c.log(f"start: source {getattr(self.src, 'path', 'camera')} at {self.fps:.2f} fps "
                   f"({'live' if self.src.live else 'file'})")
        steps = {}
        try:
            branch, steps["posture"] = self.step_posture()
            self.path.append(f"posture={steps['posture']['posture']}")
            if branch is None:
                return self._decide("NOT_TESTABLE", "no person found", steps, t_wall)
            if branch == "standing":
                return self._decide("NORMAL", "standing", steps, t_wall)
            if branch == "sitting":
                steps["support"] = self.step_support()
                self.path.append(f"support={steps['support']['support']}")
                if steps["support"]["support"] == "unsupported":
                    return self._decide("NORMAL", "sitting unsupported", steps, t_wall)
            if self.ended:
                return self._decide("NOT_TESTABLE", "video ended before the prompt", steps, t_wall)
            steps["response"] = ca = self.step_prompt_response()
            self.path.append(f"{self.test}={ca['verdict']}")
            if ca["verdict"] == "OBEYED":
                return self._decide("NORMAL", f"obeyed the prompt (hold complete "
                                    f"{ca['per_source'][ca['decided_by'][0]]['hold_complete_s']} s after it)",
                                    steps, t_wall)
            if ca["verdict"] == "ALREADY_IN_POSE":
                if self.tc["already_in_pose"] == "not_testable":
                    return self._decide("NOT_TESTABLE", f"{self.test}: pose already held before the prompt", steps,
                                        t_wall)
                self.flag(f"{self.test}: pose already held before the prompt - not a response; motion decides "
                          "(check by hand)")
            if ca["verdict"] == "NOT_ASSESSABLE":
                self.flag(f"{self.test}: arms not visible enough to judge the prompt; motion decides")
            steps["motion"] = mo = self.step_motion()
            late = mo["late_response"]
            if late is not None and late["verdict"] == "OBEYED":
                self.flag("late response: hold completed after the response window")
                self.path.append(f"{self.test}=OBEYED_LATE")
                return self._decide("NORMAL", "obeyed the prompt late", steps, t_wall)
            m = mo["motion"]
            self.path.append(f"motion={'moving' if m['moving'] else 'still'}")
            if m["moving"]:
                return self._decide("ABNORMAL", f"did not obey; movement seen (peak {m['peak_score']} at "
                                    f"{m['peak_joint']})", steps, t_wall)
            if m["judged_frac"] < cfg["motion"]["min_judged_frac"]:
                return self._decide("NOT_TESTABLE", f"did not obey; motion could only be judged in "
                                    f"{m['judged_frac']:.0%} of the frames (camera moving / person lost)",
                                    steps, t_wall)
            return self._decide("ABSENT", "did not obey; no movement", steps, t_wall)
        except Exception as e:
            import traceback
            self.c.log(traceback.format_exc(), echo=False)
            self.flag(f"error: {e!r}")
            return self._decide("NOT_TESTABLE", f"pipeline error: {e!r}", steps, t_wall)

    def _decide(self, result, reason, steps, t_wall):
        self.finish(result, reason)
        if self.motion is not None:
            try:
                self.motion.close()
            except Exception as e:
                self.flags.append(f"motion worker error: {e!r}")
        for rec in [getattr(self, "rec_posture", None)] + getattr(self, "open_recs", []):
            if rec is not None:
                rec.close()
        if self.motion is not None:
            self.ms["motion"] = list(self.motion.ms)
        med = {k: round(float(np.median(v)), 1) if v else None for k, v in self.ms.items()}
        d = dict(casualty=self.c.id, result=result, reason=reason, path=self.path, flags=self.flags,
                 source=str(getattr(self.src, "path", "camera")), mode="live" if self.src.live else "file",
                 fps=round(self.fps, 2), frames=self.frame_no,
                 observed_s=round(self.last_t - (self.timing.get("posture", {}).get("t_start") or 0.0), 2),
                 timing=self.timing, median_ms=med, wall_s=round(time.time() - t_wall, 1),
                 host=platform.node(), steps=steps, folder=str(self.c.dir))
        write_json(self.c.dir / "decision.json", d)
        return d
