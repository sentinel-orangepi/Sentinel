from __future__ import annotations

from domain import Detection, FrameIntelligence, ThreatLevel
from scene import Scene, ScenePerson

# ─── Threat Classification ────────────────────────────────────────────────────
THREAT_CLASSES: dict[str, ThreatLevel] = {
    "knife": ThreatLevel.WARNING,
    "kinfe": ThreatLevel.WARNING,
    "gun": ThreatLevel.CRITICAL,
    "pistol": ThreatLevel.CRITICAL,
    "rifle": ThreatLevel.CRITICAL,
    "weapon": ThreatLevel.WARNING,
    "machete": ThreatLevel.WARNING,
}


# ─── SceneUpdater ─────────────────────────────────────────────────────────────

class SceneUpdater:
    def update(self, scene: Scene, intel: FrameIntelligence) -> None:
        frame_idx = intel.frame_idx

        # 1. Upsert every visible person into the scene graph
        for person_track in intel.persons:
            scene.upsert_person(
                track_id=person_track.track_id,
                bbox=person_track.bbox,
                confidence=person_track.confidence,
                frame_idx=frame_idx,
                keypoints=person_track.keypoints,
            )

        # 2. Route each detection to its rightful place in the scene
        for detection in intel.detections:
            self._route_detection(scene, detection, frame_idx)

        # 3. Advance the scene clock
        scene.advance(frame_idx)

    def _route_detection(
        self,
        scene: Scene,
        detection: Detection,
        frame_idx: int,
    ) -> None:
        if detection.associated_person_id is not None:
            scene.attribute_object_to_person(
                person_id=detection.associated_person_id,
                object_class=detection.object_class,
                confidence=detection.confidence,
                bbox=detection.bbox,
                source=detection.source,
                frame_idx=frame_idx,
            )
        else:
            scene.add_unattributed_object(
                object_class=detection.object_class,
                confidence=detection.confidence,
                bbox=detection.bbox,
                frame_idx=frame_idx,
            )


# ─── SceneEvaluator ───────────────────────────────────────────────────────────

_MIN_FRAMES_FOR_WEAPON_ESCALATION = 5
_STATIONARY_WITH_WEAPON_FRAMES = 20
_HIGH_CONF_INSTANT_ESCALATION = 0.80


class SceneEvaluator:
    def evaluate(self, scene: Scene) -> list[str]:
        alerts: list[str] = []
        scene_threat = ThreatLevel.CLEAR

        for person in scene.persons.values():
            person_alerts = self._evaluate_person(person, scene.current_frame)
            alerts.extend(person_alerts)

            if person.threat_level.value > scene_threat.value:
                scene_threat = person.threat_level

        for obj in scene.unattributed_objects:
            if obj.object_class.lower() in THREAT_CLASSES:
                if ThreatLevel.ADVISORY.value > scene_threat.value:
                    scene_threat = ThreatLevel.ADVISORY
                alerts.append(
                    f"[ADVISORY] '{obj.object_class}' in scene — unattributed "
                    f"(conf={obj.confidence:.2f})"
                )

        scene.threat_level = scene_threat
        return alerts

    def _evaluate_person(
        self,
        person: ScenePerson,
        current_frame: int,
    ) -> list[str]:
        alerts: list[str] = []
        person_threat = ThreatLevel.CLEAR

        # 1. Evaluate Object Intelligence
        for obj in list(person.held_objects.values()):
            frames_since_seen = current_frame - obj.last_detected_frame
            is_active = frames_since_seen <= 2

            base_level = THREAT_CLASSES.get(obj.object_class.lower())
            if base_level is None:
                continue

            level = self._resolve_threat_level(person, obj, base_level, current_frame)

            if level.value > person_threat.value:
                person_threat = level

            if is_active:
                alerts.append(self._format_alert(person, obj, level))
                
        # 2. Evaluate Behavioral Intelligence (Pose)
        # Log to console if behavioral scores exceed typical baseline thresholds
        if person.a6_scanning_score > 0.35:
            alerts.append(f"[BEHAVIOR] Person #{person.track_id} exhibits rapid head scanning (A6={person.a6_scanning_score:.2f})")
        if person.a11_shift_score > 0.25:
            alerts.append(f"[BEHAVIOR] Person #{person.track_id} shifting weight aggressively (A11={person.a11_shift_score:.2f})")
        if person.b5_grip_score > 0.65:
            alerts.append(f"[BEHAVIOR] Person #{person.track_id} displaying retention grip posture (B5={person.b5_grip_score:.2f})")

        person.threat_level = person_threat
        person.threat_score = self._compute_threat_score(person)
        return alerts

    def _resolve_threat_level(
        self,
        person: ScenePerson,
        obj,
        base_level: ThreatLevel,
        current_frame: int,
    ) -> ThreatLevel:
        level = base_level

        if obj.confidence >= _HIGH_CONF_INSTANT_ESCALATION:
            level = _escalate(level)
        if obj.frames_held >= _MIN_FRAMES_FOR_WEAPON_ESCALATION:
            level = _escalate(level)
        if person.is_stationary and obj.frames_held >= _STATIONARY_WITH_WEAPON_FRAMES:
            level = ThreatLevel.CRITICAL

        return level

    def _compute_threat_score(self, person: ScenePerson) -> float:
        base_obj_conf = 0.0
        time_weight = 0.0

        dangerous = person.most_dangerous_object
        if dangerous is not None:
            base_obj_conf = dangerous.confidence
            time_weight = min(1.0, dangerous.frames_held / 60)

        still_modifier = 0.10 if person.is_stationary else 0.0

        behavioral_contribution = (
            (person.a6_scanning_score * 0.3)
            + (person.a11_shift_score * 0.2)
            + (person.b5_grip_score * 0.5)
        )

        combined_score = (
            (base_obj_conf * 0.4)
            + (time_weight * 0.2)
            + (behavioral_contribution * 0.3)
            + still_modifier
        )

        return round(min(1.0, combined_score), 3)

    @staticmethod
    def _format_alert(person: ScenePerson, obj, level: ThreatLevel) -> str:
        motion = "stationary" if person.is_stationary else "moving"
        return (
            f"[{level.name}] Person #{person.track_id} ({motion}) — "
            f"'{obj.object_class}' held for {obj.frames_held} frames "
            f"(conf={obj.confidence:.2f}, source={obj.source})"
        )


def _escalate(level: ThreatLevel) -> ThreatLevel:
    members = list(ThreatLevel)
    idx = members.index(level)
    return members[min(idx + 1, len(members) - 1)]