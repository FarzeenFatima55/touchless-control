"""Gesture -> mode logic (no camera / OS calls here, so it can be tested on its own)."""

# Which gesture selects which mode. None = lock (nothing changes).
MODE_GESTURES = {
    'peace': 'volume',
    'thumbs_up': 'brightness',
    'fist': None,
}
GRAB_GESTURE = 'pinch'      # pinch + move hand up/down = change value of current mode


class ModeController:
    def __init__(self, volume=50.0, brightness=50.0, hold_frames=6, gain=250.0, deadzone=0.002):
        self.values = {'volume': float(volume), 'brightness': float(brightness)}
        self.mode = None                 # 'volume', 'brightness' or None (locked)
        self.hold_frames = hold_frames   # gesture must be held this long to switch mode
        self.gain = gain                 # % change per 1.0 of normalized vertical movement
        self.deadzone = deadzone
        self._cand = None
        self._cand_count = 0
        self._last_y = None
        self.progress = 0.0              # 0..1 hold progress for UI

    def update(self, gesture, y):
        """gesture: stable gesture label or None. y: hand height in image (0=top, 1=bottom).
        Returns True if the value of the active mode changed in this call."""
        # --- mode switching (needs the gesture to be held) ---
        if gesture in MODE_GESTURES:
            if gesture == self._cand:
                self._cand_count += 1
            else:
                self._cand, self._cand_count = gesture, 1
            self.progress = min(self._cand_count / self.hold_frames, 1.0)
            if self._cand_count == self.hold_frames:
                self.mode = MODE_GESTURES[gesture]
        else:
            self._cand, self._cand_count, self.progress = None, 0, 0.0

        # --- value change while grabbing (pinch) ---
        changed = False
        if gesture == GRAB_GESTURE and self.mode is not None and y is not None:
            if self._last_y is not None:
                dy = self._last_y - y            # hand up -> positive
                if abs(dy) > self.deadzone:
                    new = self.values[self.mode] + dy * self.gain
                    self.values[self.mode] = max(0.0, min(100.0, new))
                    changed = True
            self._last_y = y
        else:
            self._last_y = None
        return changed
