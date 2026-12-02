"""Frame-time feedback and stationary refinement for SPH rendering."""

from collections import deque
from dataclasses import dataclass, field
from math import exp, isfinite
from statistics import fmean, median

import numpy as np

FRAME_TIME_LIMIT = 0.250
FRAME_HISTORY_SIZE = 30
RAMP_UP_HEADROOM = 0.90
RAMP_DOWN_THRESHOLD = 1.10
RAMP_DOWN_SAMPLES = 3
RAMP_DOWN_TIMING_TOLERANCE = 0.05
IDLE_FPS_FLOOR = 10.0
IDLE_SETTLE_SECONDS = 3.0


@dataclass(frozen=True, kw_only=True)
class SphRampSettings:
    """
    Tune SPH distance feedback during camera motion.

    Parameters
    ----------
    target_fps : float, optional
        Target frames per second while moving. Growth requires timing headroom.
    ramp_up : float, optional
        Fraction of the selection's distance span added per affordable frame.
    ramp_down : float, optional
        Exponential decay gain per unit of relative frame-time overrun.
    """

    target_fps: float = 60.0
    ramp_up: float = 0.01
    ramp_down: float = 0.6

    def __post_init__(self) -> None:
        """
        Validate the ramp settings.

        Raises
        ------
        ValueError
            If the frame target or rates are outside their supported ranges.
        """
        if not isfinite(self.target_fps) or self.target_fps <= 0:
            raise ValueError("SPH target_fps must be positive and finite")
        if not 0 < self.ramp_up <= 1:
            raise ValueError("SPH ramp_up must be greater than 0 and at most 1")
        if not isfinite(self.ramp_down) or self.ramp_down <= 0:
            raise ValueError("SPH ramp_down must be positive and finite")

    def idle_target_fps(self, still_for: float) -> float:
        """
        Lower the frame-rate target exponentially as the camera settles.

        Parameters
        ----------
        still_for : float
            Seconds since the camera matrix last changed.

        Returns
        -------
        float
            Frame-rate target between the moving target and the idle floor.
        """
        floor = min(IDLE_FPS_FLOOR, self.target_fps)
        if still_for >= IDLE_SETTLE_SECONDS:
            return floor
        progress = max(0.0, still_for) / IDLE_SETTLE_SECONDS
        return self.target_fps * (floor / self.target_fps) ** progress


DEFAULT_SPH_RAMP = SphRampSettings()


@dataclass
class FrameTimeRamp:
    """Increase distance linearly using recent timings and back off exponentially."""

    fraction: float = 0.25
    settings: SphRampSettings = DEFAULT_SPH_RAMP
    frame_times: deque[float] = field(
        default_factory=lambda: deque(maxlen=FRAME_HISTORY_SIZE), init=False
    )
    # Radius and timing before a reduction, followed by frames left to measure.
    retreat: tuple[float, float, int] | None = field(default=None, init=False)
    ineffective_retreat_time: float | None = field(default=None, init=False)

    def reset_timing(self) -> None:
        """Discard measurements and undo any unfinished reduction."""
        if self.retreat is not None:
            self.fraction = self.retreat[0]
        self.frame_times.clear()
        self.retreat = None
        self.ineffective_retreat_time = None

    def observe(self, frame_time: float) -> None:
        """
        Use one moving frame interval to update the distance fraction.

        Parameters
        ----------
        frame_time : float
            Elapsed seconds between moving draw starts.
        """
        self.frame_times.append(frame_time)
        if frame_time > FRAME_TIME_LIMIT:
            self.fraction = 0.0
            self.retreat = None
            self.ineffective_retreat_time = None
            return
        if self.fraction == 0.0:
            # Probe with one upward step once the recent window is stall-free.
            if max(self.frame_times) <= FRAME_TIME_LIMIT:
                self.fraction = self.settings.ramp_up
            return

        if self.retreat is not None:
            previous_fraction, previous_time, remaining = self.retreat
            if remaining > 1:
                self.retreat = previous_fraction, previous_time, remaining - 1
                return
            self.retreat = None
            measured_time = median(list(self.frame_times)[-RAMP_DOWN_SAMPLES:])
            if measured_time >= (1 - RAMP_DOWN_TIMING_TOLERANCE) * previous_time:
                # Keep the detail if shrinking the radius did not buy time.
                self.fraction = previous_fraction
                self.ineffective_retreat_time = measured_time
                return
            self.ineffective_retreat_time = None

        if (
            max(frame_time, fmean(self.frame_times)) * self.settings.target_fps
            <= RAMP_UP_HEADROOM
        ):
            self.fraction = min(1.0, self.fraction + self.settings.ramp_up)
            self.ineffective_retreat_time = None
            return

        if len(self.frame_times) < RAMP_DOWN_SAMPLES:
            return
        slow_time = min(frame_time, median(list(self.frame_times)[-RAMP_DOWN_SAMPLES:]))
        overrun = slow_time * self.settings.target_fps - RAMP_DOWN_THRESHOLD
        if overrun <= 0:
            return
        if (
            self.ineffective_retreat_time is not None
            and slow_time
            <= (1 + RAMP_DOWN_TIMING_TOLERANCE) * self.ineffective_retreat_time
        ):
            return
        self.retreat = self.fraction, slow_time, RAMP_DOWN_SAMPLES
        self.fraction *= max(0.5, exp(-self.settings.ramp_down * overrun))


@dataclass
class IdleRefinement:
    """Size each idle step from the measured cost of rendering more detail."""

    frame_start: float | None = None
    last_sample: tuple[float, float] | None = None
    step: float = 1 / 32
    stopped: bool = False

    def take_frame_time(self, now: float) -> float | None:
        """
        Consume the interval for the preceding projection, if one was drawn.

        Parameters
        ----------
        now : float
            Start time of the follow-up draw, in monotonic seconds.

        Returns
        -------
        float or None
            Time since the projection's draw started, or None for a cached draw.
        """
        if self.frame_start is None:
            return None
        frame_time = now - self.frame_start
        self.frame_start = None
        return frame_time

    def advance(
        self, now: float, fraction: float, still_for: float, settings: SphRampSettings
    ) -> float:
        """
        Increase detail when a stationary projection fits the relaxing budget.

        Parameters
        ----------
        now : float
            Start time of the follow-up draw, in monotonic seconds.
        fraction : float
            Distance fraction used for the preceding projection.
        still_for : float
            Seconds since the camera matrix last changed.
        settings : SphRampSettings
            Frame targets and growth rate for the active viewer.

        Returns
        -------
        float
            Distance fraction for the next draw.
        """
        frame_time = self.take_frame_time(now)
        if frame_time is not None:
            self.last_sample = fraction, frame_time
        if self.last_sample is None:
            return fraction

        # A cached draw can recheck the budget as it relaxes. The last actual
        # projection remains the cost estimate until the next radius is drawn.
        _, frame_time = self.last_sample
        idle_floor = min(IDLE_FPS_FLOOR, settings.target_fps)
        if frame_time >= FRAME_TIME_LIMIT or frame_time * idle_floor > RAMP_UP_HEADROOM:
            self.stopped = True
        elif frame_time * settings.idle_target_fps(still_for) <= RAMP_UP_HEADROOM:
            return min(1.0, fraction + settings.ramp_up)
        return fraction

    def observe(self, now: float, fraction: float) -> None:
        """
        Use the preceding projection to choose a small increase in frame time.

        Parameters
        ----------
        now : float
            Start time of the follow-up draw, in monotonic seconds.
        fraction : float
            Distance fraction used for the preceding projection.
        """
        frame_time = self.take_frame_time(now)
        if frame_time is None:
            return
        if frame_time >= FRAME_TIME_LIMIT:
            self.stopped = True
            return

        # Estimate the local slope from two rendered fractions. A positive
        # floor keeps steps small even when the measured cost is flat or noisy.
        slope = 0.25
        if self.last_sample is not None:
            previous_fraction, previous_time = self.last_sample
            if fraction > previous_fraction:
                slope = max(
                    slope, (frame_time - previous_time) / (fraction - previous_fraction)
                )
        self.last_sample = fraction, frame_time
        time_step = min(0.010, FRAME_TIME_LIMIT - frame_time)
        self.step = min(1 / 32, time_step / slope)
        self.stopped = self.step < min(1 / 4096, 1 - fraction)


@dataclass
class AdaptiveSphRadius:
    """Tune the radius in motion, with optional stationary refinement."""

    ramp: FrameTimeRamp = field(default_factory=FrameTimeRamp)
    idle: IdleRefinement = field(default_factory=IdleRefinement)
    legacy_idle_refinement: bool = field(default=False, kw_only=True)
    fraction: float = 0.25
    camera_key: bytes | None = None
    camera_changed_at: float = 0.0
    previous_moving_frame: float | None = None
    refine_at: float = 0.0
    input_pending: bool = False
    idle_baseline: tuple[float, float | None] | None = field(default=None, init=False)
    radius_reference: tuple[float, float] | None = field(default=None, init=False)

    def accept_input(self) -> None:
        """Restart idle timing on the next frame at the displayed radius."""
        self.input_pending = True

    def update(
        self,
        now: float,
        camera_key: bytes,
        *,
        displayed_radius: float | None = None,
        viewport_changed: bool = False,
    ) -> bool:
        """
        Choose the distance fraction from frame pacing and camera motion.

        Parameters
        ----------
        now : float
            Current frame start time from a monotonic clock, in seconds.
        camera_key : bytes
            Current world transform of the camera after applying the controls.
        displayed_radius : float or None, optional
            Physical cutoff of the preceding projection, or None for full coverage.
        viewport_changed : bool, optional
            Whether the viewport dimensions changed since the preceding frame.

        Returns
        -------
        bool
            Whether another redraw is needed to refine the stationary view.
        """
        moved = camera_key != self.camera_key
        if viewport_changed or moved or self.input_pending:
            self.input_pending = False
            if viewport_changed:
                # Time spent reallocating or presenting a different target
                # cannot guide the next radius. Keep the displayed fraction.
                self.ramp.reset_timing()
                if self.previous_moving_frame is not None:
                    self.ramp.fraction = self.fraction
                self.idle = IdleRefinement()
            elif moved and self.previous_moving_frame is not None:
                self.ramp.observe(now - self.previous_moving_frame)
                self.fraction = self.ramp.fraction
                if self.fraction == 0.0:
                    self.radius_reference = None
            else:
                if self.previous_moving_frame is not None:
                    self.ramp.reset_timing()
                if self.previous_moving_frame is not None or self.camera_key is None:
                    self.fraction = self.ramp.fraction
                elif moved:
                    if self.idle_baseline is not None:
                        self.fraction, baseline_radius = self.idle_baseline
                        self.idle_baseline = None
                        if baseline_radius == 0.0:
                            self.fraction = 0.0
                        self.radius_reference = (
                            (self.fraction, baseline_radius)
                            if self.fraction > 0 and baseline_radius is not None
                            else None
                        )
                    self.ramp.fraction = self.fraction
                self.idle = IdleRefinement()
            self.previous_moving_frame = (
                now
                if moved and not viewport_changed and self.camera_key is not None
                else None
            )
            self.camera_key = camera_key
            self.camera_changed_at = now
            self.idle.frame_start = None
            self.refine_at = now + 0.15
            return self.fraction < 1.0

        if self.previous_moving_frame is not None:
            self.previous_moving_frame = None
            self.ramp.reset_timing()
            if self.fraction != self.ramp.fraction:
                self.fraction = self.ramp.fraction
                self.idle.frame_start = None
        if self.idle.stopped or self.fraction == 1.0:
            return False
        previous_fraction = self.fraction
        if not self.legacy_idle_refinement:
            self.fraction = self.idle.advance(
                now, self.fraction, now - self.camera_changed_at, self.ramp.settings
            )
        else:
            self.idle.observe(now, self.fraction)
            if not self.idle.stopped and now >= self.refine_at:
                self.fraction = min(1.0, self.fraction + self.idle.step)
        if self.fraction > previous_fraction and self.idle_baseline is None:
            self.idle_baseline = previous_fraction, displayed_radius
        return not self.idle.stopped and self.fraction < 1.0

    def radius(
        self, position: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> float | None:
        """
        Convert the distance fraction to a cutoff around the camera.

        Parameters
        ----------
        position : np.ndarray
            Camera position in physical kpc.
        lower, upper : np.ndarray
            Opposite corners of the active selection bounds in physical kpc.

        Returns
        -------
        float or None
            Radius in physical kpc, or None to admit all distances.
        """
        if self.fraction == 1.0:
            return None
        if self.fraction == 0.0:
            return 0.0
        if self.radius_reference is not None:
            fraction, radius = self.radius_reference
            # Keep the restored kpc radius as the basis for subsequent steps.
            return radius * (self.fraction / fraction)
        low = lower.astype(np.float64) - position
        high = upper.astype(np.float64) - position
        nearest = np.linalg.norm(np.maximum(np.maximum(low, -high), 0))
        farthest = np.linalg.norm(np.maximum(-low, high))
        return float(nearest + self.fraction * (farthest - nearest))
