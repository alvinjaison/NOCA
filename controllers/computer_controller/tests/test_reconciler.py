import unittest
from unittest.mock import patch

from pydantic import ValidationError

from computer_controller.contracts.actions import (
    ActionTransactionRequest,
    ClickAction,
    CollapseAction,
    DecrementAction,
    DragAction,
    ExpandAction,
    FocusAction,
    HoldKeyAction,
    HotkeyAction,
    IncrementAction,
    InvokeAction,
    KeyPressAction,
    MouseDownAction,
    MouseUpAction,
    MovePointerAction,
    PressAction,
    ScrollAction,
    ScrollDeltaAction,
    ScrollDirection,
    SelectAction,
    SetTextAction,
    SetValueAction,
    TypeTextAction,
)
from computer_controller.contracts.adapters import (
    AdapterCapabilities,
    AdapterMethod,
    VisualPreflightCheck,
)
from computer_controller.contracts.base import UNSET, UnsetType
from computer_controller.contracts.errors import ErrorCode
from computer_controller.contracts.execution import (
    GroundedDragTarget,
    GroundedSemanticTarget,
    GroundedVisualTarget,
    PreconditionKind,
    PreconditionPhase,
    PreconditionStatus,
    ReconcileAccepted,
    ReconcileRejected,
    RequestContext,
    admission_integrity_hash,
)
from computer_controller.contracts.roots import RootCapability
from computer_controller.contracts.scalars import (
    MAX_SAFE_JSON_INTEGER,
    AuthContext,
    CoordinateSpace,
    Lane,
    LeaseMode,
    Rect,
    RootKind,
    RoundingRule,
)
from computer_controller.contracts.scheduler import (
    EpochPolicy,
    ResourceAdmissionSnapshot,
)
from computer_controller.contracts.serialization import (
    canonical_request_bytes,
    canonical_request_hash,
)
from computer_controller.contracts.states import SemanticActionName
from computer_controller.contracts.stores import (
    RootLifecycle,
    StateFound,
    StateMissing,
    StateMissingReason,
)
from computer_controller.contracts.targets import (
    CoordinatePoint,
    FocusedTarget,
    SemanticRefTarget,
    VisualPointTarget,
)
from computer_controller.contracts.testing import (
    ManualClock,
    RecordingResourceScheduler,
    RecordingRootRegistry,
    RecordingSemanticStateStore,
    RecordingVisualStateStore,
)
from computer_controller.contracts.testing.builders import build_root_record
from computer_controller.contracts.verification import (
    Expectation,
    RootVerificationCondition,
)
from computer_controller.core.identities import OpaqueIdAuthority
from computer_controller.core.reconciler import (
    SemanticWorkerSnapshot,
    StrictReconciler,
    VisualPlanningSnapshot,
)
from computer_controller.core.resource_lifecycle import root_resource_key
from computer_controller.tests.test_state_stores import (
    PRINCIPAL_A,
    PRINCIPAL_B,
    internal_node,
    native_look,
    semantic_record,
    visual_record,
)


DESKTOP_KEY = "desktop:synthetic"
ROOT_KEY = "window:synthetic:1:1"


def context(clock, *, lane):
    return RequestContext(
        contract_version=1,
        request_id="req_reconciler_test",
        route="/actions",
        admitted_at_wall=clock.wall_timestamp(),
        admitted_at_monotonic_ns=clock.monotonic_ns(),
        absolute_deadline_monotonic_ns=clock.monotonic_ns() + 30_000_000_000,
        auth=AuthContext(
            principal_id="principal-test",
            principal_hash=PRINCIPAL_A,
            scopes=[f"computer.act.{lane.value}"],
            token_fingerprint="f" * 16,
        ),
        trace_id="trace_reconciler_test",
        cancellation_id="cancel_reconciler_test",
    )


def visual_snapshot(
    *,
    checks=None,
    valid_keys=None,
    rounding_rule=RoundingRule.NEAREST_HALF_AWAY_FROM_ZERO,
):
    return VisualPlanningSnapshot(
        provider="synthetic",
        capabilities=AdapterCapabilities(
            methods=[
                AdapterMethod.PREFLIGHT_VISUAL,
                AdapterMethod.DISPATCH_VISUAL_POINTER,
                AdapterMethod.DISPATCH_VISUAL_KEYBOARD,
            ],
            pointer_backend="synthetic-pointer",
            keyboard_backend="synthetic-keyboard",
            visual_preflight_checks=(
                list(VisualPreflightCheck) if checks is None else checks
            ),
            rounding_rule=rounding_rule,
            platform_details={"fixture": True},
        ),
        desktop_resource_key=DESKTOP_KEY,
        valid_keys=(
            frozenset({"enter", "control", "s"})
            if valid_keys is None
            else frozenset(valid_keys)
        ),
        key_aliases={"ctrl": "control"},
    )


class ReconcilerFixture:
    def __init__(
        self,
        lane,
        *,
        checks=None,
        root_kind=RootKind.WINDOW,
        semantic_actions=None,
        visual_rounding_rule=RoundingRule.NEAREST_HALF_AWAY_FROM_ZERO,
        monotonic_ns=None,
    ):
        self.clock = (
            ManualClock()
            if monotonic_ns is None
            else ManualClock(monotonic_ns=monotonic_ns)
        )
        self.identities = OpaqueIdAuthority(
            key=b"r" * 32,
            nonce_source=lambda size: b"n" * size,
        )
        self.service_instance_id = self.identities.service_instance_id
        native_surface_identity = {
            RootKind.DESKTOP: "synthetic",
            RootKind.DISPLAY: "synthetic-display",
        }.get(root_kind, "1")
        base_root = build_root_record(lane=lane)
        self.root = base_root.model_copy(
            update={
                "descriptor": base_root.descriptor.model_copy(
                    update={"kind": root_kind}
                ),
                "principal_hash": PRINCIPAL_A,
                "service_instance_id": self.service_instance_id,
                "native_surface_identity": native_surface_identity,
            }
        )
        state_resource_key = root_resource_key(self.root)
        if lane == Lane.SEMANTIC:
            node = internal_node(1)
            node = node.model_copy(
                update={
                    "public": node.public.model_copy(
                        update={
                            "actions": (
                                [SemanticActionName.PRESS]
                                if semantic_actions is None
                                else list(semantic_actions)
                            ),
                            "enabled": True,
                            "visible": True,
                        }
                    ),
                    "native_element_token": "native-element-1",
                }
            )
            self.record = semantic_record(
                self.clock,
                1,
                look=native_look(0),
                nodes=[node],
                service_instance_id=self.service_instance_id,
            )
            semantic_result = StateFound(
                found=True,
                record=self.record,
                readable=True,
                actionable=True,
                invalidation_reasons=[],
            )
            visual_result = StateMissing(
                found=False,
                reason=StateMissingReason.NOT_FOUND,
            )
        else:
            self.record = visual_record(
                self.clock,
                1,
                service_instance_id=self.service_instance_id,
            )
            semantic_result = StateMissing(
                found=False,
                reason=StateMissingReason.NOT_FOUND,
            )
            visual_result = StateFound(
                found=True,
                record=self.record,
                readable=True,
                actionable=True,
                invalidation_reasons=[],
            )
        self.record = self.record.model_copy(
            update={
                "header": self.record.header.model_copy(
                    update={"resource_key": state_resource_key}
                )
            }
        )
        if lane == Lane.SEMANTIC:
            semantic_result = semantic_result.model_copy(
                update={"record": self.record}
            )
        else:
            visual_result = visual_result.model_copy(
                update={"record": self.record}
            )
        self.semantic_store = RecordingSemanticStateStore(get=semantic_result)
        self.visual_store = RecordingVisualStateStore(get=visual_result)
        self.root_registry = RecordingRootRegistry(lookup=self.root)
        snapshots = {
            state_resource_key: ResourceAdmissionSnapshot(
                contract_version=1,
                resource_key=state_resource_key,
                current_epoch=0,
            ),
            DESKTOP_KEY: ResourceAdmissionSnapshot(
                contract_version=1,
                resource_key=DESKTOP_KEY,
                current_epoch=0,
            ),
        }
        self.scheduler = RecordingResourceScheduler(
            inspect_resource_binding=lambda key, principal: snapshots.get(key)
        )
        self.reconciler = StrictReconciler(
            semantic_state_store=self.semantic_store,
            visual_state_store=self.visual_store,
            root_registry=self.root_registry,
            scheduler=self.scheduler,
            identities=self.identities,
            clock=self.clock,
            semantic_worker=SemanticWorkerSnapshot(
                provider="synthetic",
                slot_id=0,
                generation=1,
            ),
            visual=visual_snapshot(
                checks=checks,
                rounding_rule=visual_rounding_rule,
            ),
        )

    def reconcile(self, actions, *, deadline_ms=30_000):
        request = ActionTransactionRequest(
            state_id=self.record.header.state_id,
            deadline_ms=deadline_ms,
            actions=actions,
        )
        ctx = context(self.clock, lane=self.record.header.lane)
        if deadline_ms != 30_000:
            ctx = ctx.model_copy(
                update={
                    "absolute_deadline_monotonic_ns": (
                        ctx.admitted_at_monotonic_ns + deadline_ms * 1_000_000
                    )
                }
            )
        return self.reconciler.reconcile(ctx, request)


class StrictReconcilerTests(unittest.TestCase):
    def test_semantic_exact_grounding_and_plan(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        result = fixture.reconcile(
            [
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ]
        )
        self.assertIsInstance(result, ReconcileAccepted)
        action = result.plan.actions[0]
        self.assertIsInstance(action.grounded_target, GroundedSemanticTarget)
        self.assertEqual(action.execution_path, "semantic_press")
        self.assertFalse(action.physical_input_required)
        self.assertEqual(
            [claim.resource_key for claim in result.plan.aggregate_resource_claims],
            [ROOT_KEY],
        )
        self.assertEqual(len(result.plan.admission_hash), 64)
        self.assertEqual(
            {call.method for call in fixture.scheduler.calls},
            {"inspect_resource_binding"},
        )

    def test_semantic_action_rejects_disabled_or_hidden_target(self):
        action = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )
        cases = (
            ("disabled", {"enabled": False}),
            ("hidden", {"visible": False}),
        )

        for label, public_update in cases:
            with self.subTest(target_state=label):
                fixture = ReconcilerFixture(Lane.SEMANTIC)
                node = fixture.record.nodes[0]
                node = node.model_copy(
                    update={
                        "public": node.public.model_copy(update=public_update)
                    }
                )
                record = fixture.record.model_copy(update={"nodes": [node]})
                fixture.semantic_store.responses["get"] = StateFound(
                    found=True,
                    record=record,
                    readable=True,
                    actionable=True,
                    invalidation_reasons=[],
                )

                result = fixture.reconcile([action])

                self.assertIsInstance(result, ReconcileRejected)
                self.assertEqual(result.error.code, ErrorCode.INVALID_TARGET)
                self.assertEqual(result.error.details.target_kind, "semantic")
                self.assertNotIn(
                    "acquire",
                    [call.method for call in fixture.scheduler.calls],
                )

    def test_semantic_action_rejects_unknown_enabled_or_visible_target(self):
        action = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )
        for field in ("enabled", "visible"):
            with self.subTest(field=field):
                fixture = ReconcilerFixture(Lane.SEMANTIC)
                node = fixture.record.nodes[0]
                node = node.model_copy(
                    update={
                        "public": node.public.model_copy(update={field: UNSET})
                    }
                )
                record = fixture.record.model_copy(update={"nodes": [node]})
                fixture.semantic_store.responses["get"] = StateFound(
                    found=True,
                    record=record,
                    readable=True,
                    actionable=True,
                    invalidation_reasons=[],
                )

                result = fixture.reconcile([action])

                self.assertIsInstance(result, ReconcileRejected)
                self.assertEqual(result.error.code, ErrorCode.INVALID_TARGET)
                self.assertEqual(result.error.details.target_kind, "semantic")
                self.assertIn(field, result.error.details.reason)
                self.assertNotIn(
                    "acquire",
                    [call.method for call in fixture.scheduler.calls],
                )

    def test_phase_one_semantic_action_matrix(self):
        target = SemanticRefTarget(ref="@e1")
        cases = (
            (PressAction(action="press", target=target), SemanticActionName.PRESS),
            (FocusAction(action="focus", target=target), SemanticActionName.FOCUS),
            (
                SetValueAction(action="set_value", target=target, value=1),
                SemanticActionName.SET_VALUE,
            ),
            (
                SetTextAction(action="set_text", target=target, text="value"),
                SemanticActionName.SET_TEXT,
            ),
            (
                IncrementAction(action="increment", target=target),
                SemanticActionName.INCREMENT,
            ),
            (
                DecrementAction(action="decrement", target=target),
                SemanticActionName.DECREMENT,
            ),
            (SelectAction(action="select", target=target), SemanticActionName.SELECT),
            (ExpandAction(action="expand", target=target), SemanticActionName.EXPAND),
            (
                CollapseAction(action="collapse", target=target),
                SemanticActionName.COLLAPSE,
            ),
            (InvokeAction(action="invoke", target=target), SemanticActionName.INVOKE),
            (
                ScrollAction(
                    action="scroll",
                    target=target,
                    direction=ScrollDirection.DOWN,
                    amount=1,
                ),
                SemanticActionName.SCROLL_DOWN,
            ),
        )
        for action, advertised in cases:
            with self.subTest(action=action.action):
                fixture = ReconcilerFixture(Lane.SEMANTIC)
                node = fixture.record.nodes[0]
                node = node.model_copy(
                    update={
                        "public": node.public.model_copy(
                            update={"actions": [advertised]}
                        )
                    }
                )
                record = fixture.record.model_copy(update={"nodes": [node]})
                fixture.semantic_store.responses["get"] = StateFound(
                    found=True,
                    record=record,
                    readable=True,
                    actionable=True,
                    invalidation_reasons=[],
                )
                result = fixture.reconcile([action])
                self.assertIsInstance(result, ReconcileAccepted)
                self.assertEqual(
                    result.plan.actions[0].execution_path,
                    f"semantic_{advertised.value}",
                )

    def test_semantic_type_text_is_explicitly_deferred_in_phase_one(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        node = fixture.record.nodes[0]
        node = node.model_copy(
            update={
                "public": node.public.model_copy(
                    update={"actions": [SemanticActionName.SET_TEXT]}
                )
            }
        )
        record = fixture.record.model_copy(update={"nodes": [node]})
        fixture.semantic_store.responses["get"] = StateFound(
            found=True,
            record=record,
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )

        result = fixture.reconcile(
            [
                TypeTextAction(
                    action="type_text",
                    target=SemanticRefTarget(ref="@e1"),
                    text="value",
                )
            ]
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        self.assertEqual(result.error.details.capability, "action.type_text.semantic")

    def test_visual_snapshot_rejects_non_desktop_resource_key(self):
        valid = visual_snapshot()

        with self.assertRaisesRegex(ValueError, "desktop"):
            VisualPlanningSnapshot(
                provider=valid.provider,
                capabilities=valid.capabilities,
                desktop_resource_key=ROOT_KEY,
                valid_keys=valid.valid_keys,
                key_aliases=valid.key_aliases,
                geometry_tolerance_px=valid.geometry_tolerance_px,
            )

    def test_visual_plan_defers_geometry_when_registry_bounds_are_missing(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        source = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )
        result = fixture.reconcile([ClickAction(action="click", target=source)])
        self.assertIsInstance(result, ReconcileAccepted)
        action = result.plan.actions[0]
        self.assertIsInstance(action.grounded_target, GroundedVisualTarget)
        self.assertEqual(action.grounded_target.desktop_point.x, 10)
        self.assertEqual(action.normalized_action.target.point.space, CoordinateSpace.DESKTOP_PX)
        self.assertTrue(action.physical_input_required)
        checks = {(item.kind, item.phase, item.status) for item in action.preconditions}
        self.assertNotIn(
            (
                PreconditionKind.GEOMETRY,
                PreconditionPhase.RECONCILE,
                PreconditionStatus.PASSED,
            ),
            checks,
        )
        self.assertIn(
            (
                PreconditionKind.GEOMETRY,
                PreconditionPhase.UNDER_INPUT_LOCK,
                PreconditionStatus.PENDING,
            ),
            checks,
        )
        self.assertIn(
            (
                PreconditionKind.HIT_TEST,
                PreconditionPhase.UNDER_INPUT_LOCK,
                PreconditionStatus.PENDING,
            ),
            checks,
        )
        self.assertIn(
            (
                PreconditionKind.NOT_OCCLUDED,
                PreconditionPhase.UNDER_INPUT_LOCK,
                PreconditionStatus.PENDING,
            ),
            checks,
        )
        self.assertEqual(
            [claim.resource_key for claim in result.plan.aggregate_resource_claims],
            [DESKTOP_KEY, ROOT_KEY],
        )
        pending_codes = {
            item.kind: item.failure_code
            for item in action.preconditions
            if item.status == PreconditionStatus.PENDING
        }
        self.assertEqual(
            pending_codes[PreconditionKind.GEOMETRY],
            ErrorCode.VISUAL_GEOMETRY_CHANGED.value,
        )
        self.assertEqual(
            pending_codes[PreconditionKind.NOT_OCCLUDED],
            ErrorCode.VISUAL_TARGET_OCCLUDED.value,
        )
        self.assertEqual(
            action.grounded_target.expected_hit_root_id,
            fixture.root.descriptor.root_id,
        )

    def test_desktop_and_display_plans_omit_window_hit_checks(self):
        source = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )
        checks = [
            check
            for check in VisualPreflightCheck
            if check
            not in {
                VisualPreflightCheck.HIT_TEST,
                VisualPreflightCheck.NOT_OCCLUDED,
            }
        ]

        for root_kind in (RootKind.DESKTOP, RootKind.DISPLAY):
            with self.subTest(root_kind=root_kind):
                fixture = ReconcilerFixture(
                    Lane.VISUAL,
                    checks=checks,
                    root_kind=root_kind,
                )

                result = fixture.reconcile(
                    [ClickAction(action="click", target=source)]
                )

                self.assertIsInstance(result, ReconcileAccepted)
                action = result.plan.actions[0]
                self.assertIsInstance(
                    action.grounded_target,
                    GroundedVisualTarget,
                )
                self.assertIsInstance(
                    action.grounded_target.expected_hit_root_id,
                    UnsetType,
                )
                pending = {
                    item.kind
                    for item in action.preconditions
                    if item.status == PreconditionStatus.PENDING
                }
                self.assertNotIn(PreconditionKind.HIT_TEST, pending)
                self.assertNotIn(PreconditionKind.NOT_OCCLUDED, pending)

    def test_visual_plan_uses_fresh_snapshot_rounding_rule(self):
        fixture = ReconcilerFixture(
            Lane.VISUAL,
            visual_rounding_rule=RoundingRule.FLOOR,
        )
        self.assertEqual(
            fixture.record.geometry.rounding_rule,
            RoundingRule.NEAREST_HALF_AWAY_FROM_ZERO,
        )
        source = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.75,
                y=20.75,
            )
        )

        result = fixture.reconcile([ClickAction(action="click", target=source)])

        self.assertIsInstance(result, ReconcileAccepted)
        action = result.plan.actions[0]
        self.assertIsInstance(action.grounded_target, GroundedVisualTarget)
        self.assertEqual(action.grounded_target.desktop_point.x, 10)
        self.assertEqual(action.grounded_target.desktop_point.y, 20)
        self.assertEqual(action.normalized_action.target.point.x, 10.0)
        self.assertEqual(action.normalized_action.target.point.y, 20.0)

    def test_visual_plan_marks_matching_registry_geometry_as_passed(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        descriptor = fixture.root.descriptor.model_copy(
            update={"bounds": Rect(x=0.0, y=0.0, width=100.0, height=100.0)}
        )
        fixture.root_registry.responses["lookup"] = fixture.root.model_copy(
            update={"descriptor": descriptor}
        )
        source = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )

        result = fixture.reconcile([ClickAction(action="click", target=source)])

        self.assertIsInstance(result, ReconcileAccepted)
        checks = {
            (item.kind, item.phase, item.status)
            for item in result.plan.actions[0].preconditions
        }
        self.assertIn(
            (
                PreconditionKind.GEOMETRY,
                PreconditionPhase.RECONCILE,
                PreconditionStatus.PASSED,
            ),
            checks,
        )

    def test_clipped_capture_uses_full_window_bounds_and_rejects_real_movement(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        bounds = Rect(x=0, y=0, width=100, height=150)
        record = fixture.record.model_copy(update={"root_bounds": bounds})
        fixture.visual_store.responses["get"] = fixture.visual_store.responses["get"].model_copy(update={"record": record})
        fixture.root_registry.responses["lookup"] = fixture.root.model_copy(
            update={"descriptor": fixture.root.descriptor.model_copy(update={"bounds": bounds})}
        )
        action = ClickAction(action="click", target=VisualPointTarget(
            point=CoordinatePoint(space=CoordinateSpace.CAPTURE_PX, x=10, y=20)
        ))
        accepted = fixture.reconcile([action])
        self.assertIsInstance(accepted, ReconcileAccepted)
        self.assertEqual(accepted.plan.actions[0].grounded_target.captured_root_bounds, bounds)
        fixture.root_registry.responses["lookup"] = fixture.root.model_copy(
            update={"descriptor": fixture.root.descriptor.model_copy(update={"bounds": bounds.model_copy(update={"y": 20})})}
        )
        self.assertNotIsInstance(fixture.reconcile([action]), ReconcileAccepted)

    def test_visual_keyboard_does_not_depend_on_recorded_geometry(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        descriptor = fixture.root.descriptor.model_copy(
            update={"bounds": Rect(x=10.0, y=0.0, width=100.0, height=100.0)}
        )
        fixture.root_registry.responses["lookup"] = fixture.root.model_copy(
            update={"descriptor": descriptor}
        )

        result = fixture.reconcile(
            [
                KeyPressAction(
                    action="key_press",
                    target=FocusedTarget(focused=True),
                    key="enter",
                )
            ]
        )

        self.assertIsInstance(result, ReconcileAccepted)
        self.assertNotIn(
            PreconditionKind.GEOMETRY,
            [item.kind for item in result.plan.actions[0].preconditions],
        )

    def test_visual_key_normalization_and_focus_plan(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        result = fixture.reconcile(
            [
                HotkeyAction(
                    action="hotkey",
                    target=FocusedTarget(focused=True),
                    keys=["CTRL", "S"],
                )
            ]
        )
        self.assertIsInstance(result, ReconcileAccepted)
        action = result.plan.actions[0]
        self.assertEqual(list(action.normalized_action.keys), ["control", "s"])
        self.assertIn(
            PreconditionKind.FOCUS_OWNER,
            [item.kind for item in action.preconditions],
        )
        pending_codes = {
            item.kind: item.failure_code
            for item in action.preconditions
            if item.status == PreconditionStatus.PENDING
        }
        self.assertEqual(
            pending_codes[PreconditionKind.ROOT_EXISTS],
            ErrorCode.VISUAL_FOCUS_PRECONDITION_FAILED.value,
        )
        self.assertEqual(
            pending_codes[PreconditionKind.FOCUS_OWNER],
            ErrorCode.VISUAL_FOCUS_PRECONDITION_FAILED.value,
        )

    def test_visual_keys_must_be_in_the_enabled_platform_vocabulary(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        result = fixture.reconcile(
            [
                KeyPressAction(
                    action="key_press",
                    target=FocusedTarget(focused=True),
                    key="x",
                )
            ]
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_TARGET)
        self.assertEqual(result.error.details.target_kind, "key")

    def test_hotkey_aliases_cannot_normalize_to_duplicate_keys(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        result = fixture.reconcile(
            [
                HotkeyAction(
                    action="hotkey",
                    target=FocusedTarget(focused=True),
                    keys=["ctrl", "control"],
                )
            ]
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_TARGET)
        self.assertIn("duplicate", result.error.details.reason)

    def test_phase_one_visual_action_matrix(self):
        target = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )
        pointer_cases = (
            ClickAction(action="click", target=target),
            MovePointerAction(action="move_pointer", target=target),
            DragAction(action="drag", **{"from": target}, to=target),
            ScrollAction(
                action="scroll",
                target=target,
                direction=ScrollDirection.DOWN,
                amount=1,
            ),
            ScrollDeltaAction(
                action="scroll_delta",
                target=target,
                delta_x=0,
                delta_y=-1,
            ),
        )
        keyboard_cases = (
            TypeTextAction(
                action="type_text",
                target=FocusedTarget(focused=True),
                text="text",
            ),
            KeyPressAction(
                action="key_press",
                target=FocusedTarget(focused=True),
                key="ENTER",
            ),
            HotkeyAction(
                action="hotkey",
                target=FocusedTarget(focused=True),
                keys=["CTRL", "S"],
            ),
            HoldKeyAction(
                action="hold_key",
                target=FocusedTarget(focused=True),
                key="ENTER",
                duration_ms=1,
            ),
        )
        for action in pointer_cases + keyboard_cases:
            with self.subTest(action=action.action):
                result = ReconcilerFixture(Lane.VISUAL).reconcile([action])
                self.assertIsInstance(result, ReconcileAccepted)
                self.assertTrue(result.plan.actions[0].physical_input_required)

        paired = ReconcilerFixture(Lane.VISUAL).reconcile(
            [
                MouseDownAction(action="mouse_down", target=target),
                MouseUpAction(action="mouse_up"),
            ]
        )
        self.assertIsInstance(paired, ReconcileAccepted)

    def test_drag_plan_preserves_both_grounded_endpoints(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        start = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )
        end = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=70.0,
                y=80.0,
            )
        )

        result = fixture.reconcile(
            [DragAction(action="drag", **{"from": start}, to=end)]
        )

        self.assertIsInstance(result, ReconcileAccepted)
        grounded = result.plan.actions[0].grounded_target
        self.assertIsInstance(grounded, GroundedDragTarget)
        self.assertEqual(grounded.start.source_target, start)
        self.assertEqual(grounded.start.capture_point.x, 10.0)
        self.assertEqual(grounded.start.desktop_point.x, 10)
        self.assertEqual(grounded.end.source_target, end)
        self.assertEqual(grounded.end.capture_point.x, 70.0)
        self.assertEqual(grounded.end.desktop_point.x, 70)

    def test_missing_preflight_capability_rejects_without_acquisition(self):
        checks = [
            check
            for check in VisualPreflightCheck
            if check != VisualPreflightCheck.NOT_OCCLUDED
        ]
        fixture = ReconcilerFixture(Lane.VISUAL, checks=checks)
        source = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )
        result = fixture.reconcile([ClickAction(action="click", target=source)])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        self.assertNotIn("acquire", [call.method for call in fixture.scheduler.calls])
        self.assertNotIn(
            "acquire_physical_token",
            [call.method for call in fixture.scheduler.calls],
        )

    def test_unmatched_mouse_up_rejects_complete_batch(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        result = fixture.reconcile([MouseUpAction(action="mouse_up")])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_REQUEST)

    def test_unmatched_mouse_down_rejects_complete_batch(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        target = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )
        result = fixture.reconcile(
            [MouseDownAction(action="mouse_down", target=target)]
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_REQUEST)
        self.assertIn("matching mouse_up", result.error.details.reason)

    def test_composite_pointer_action_cannot_reuse_a_held_button(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        target = VisualPointTarget(
            point=CoordinatePoint(
                space=CoordinateSpace.CAPTURE_PX,
                x=10.0,
                y=20.0,
            )
        )
        result = fixture.reconcile(
            [
                MouseDownAction(action="mouse_down", target=target),
                ClickAction(action="click", target=target),
                MouseUpAction(action="mouse_up"),
            ]
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_REQUEST)
        self.assertIn("already-held", result.error.details.reason)

    def test_impossible_explicit_duration_rejected(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        result = fixture.reconcile(
            [
                HoldKeyAction(
                    action="hold_key",
                    target=FocusedTarget(focused=True),
                    key="enter",
                    duration_ms=500,
                )
            ],
            deadline_ms=100,
        )
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.DEADLINE_EXCEEDED)

    def test_duration_equal_to_remaining_deadline_is_rejected(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        result = fixture.reconcile(
            [
                HoldKeyAction(
                    action="hold_key",
                    target=FocusedTarget(focused=True),
                    key="enter",
                    duration_ms=100,
                )
            ],
            deadline_ms=100,
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.DEADLINE_EXCEEDED)

    def test_hydration_cannot_return_a_plan_after_the_deadline(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        found = fixture.semantic_store.responses["get"]

        def delayed_get(_request):
            fixture.clock.advance_ms(150)
            return found

        fixture.semantic_store.responses["get"] = delayed_get
        result = fixture.reconcile(
            [
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ],
            deadline_ms=100,
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.DEADLINE_EXCEEDED)

    def test_invalid_late_action_returns_no_partial_plan(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        actions = [
            ClickAction(
                action="click",
                target=SemanticRefTarget(ref="@e1"),
            )
            for _ in range(19)
        ]
        actions.append(
            ClickAction(
                action="click",
                target=SemanticRefTarget(ref="@e404"),
            )
        )
        result = fixture.reconcile(actions)
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.TARGET_GONE)
        self.assertFalse(hasattr(result, "plan"))

    def test_invalid_action_at_each_position_rejects_twenty_action_batch(self):
        valid = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )
        invalid = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e404"),
        )

        for invalid_index in range(20):
            with self.subTest(invalid_index=invalid_index):
                fixture = ReconcilerFixture(Lane.SEMANTIC)
                actions = [valid for _ in range(20)]
                actions[invalid_index] = invalid

                result = fixture.reconcile(actions)

                self.assertIsInstance(result, ReconcileRejected)
                self.assertEqual(result.error.code, ErrorCode.TARGET_GONE)
                self.assertFalse(hasattr(result, "plan"))
                self.assertNotIn(
                    "acquire",
                    [call.method for call in fixture.scheduler.calls],
                )

    def test_context_authorization_and_state_boundaries_are_typed(self):
        action = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )

        for request_update in (
            {"run_id": "run-request"},
            {"idempotency_key": "idem-request"},
        ):
            with self.subTest(request_update=request_update):
                fixture = ReconcilerFixture(Lane.SEMANTIC)
                request = ActionTransactionRequest(
                    state_id=fixture.record.header.state_id,
                    actions=[action],
                    **request_update,
                )
                ctx = context(fixture.clock, lane=Lane.SEMANTIC)

                result = fixture.reconciler.reconcile(ctx, request)

                self.assertIsInstance(result, ReconcileRejected)
                self.assertEqual(result.error.code, ErrorCode.INVALID_REQUEST)

        fixture = ReconcilerFixture(Lane.SEMANTIC)
        ctx = context(fixture.clock, lane=Lane.SEMANTIC)
        ctx = ctx.model_copy(
            update={"auth": ctx.auth.model_copy(update={"scopes": []})}
        )
        request = ActionTransactionRequest(
            state_id=fixture.record.header.state_id,
            actions=[action],
        )
        result = fixture.reconciler.reconcile(ctx, request)
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.SCOPE_REQUIRED)

        fixture = ReconcilerFixture(Lane.SEMANTIC)
        ctx = context(fixture.clock, lane=Lane.SEMANTIC)
        ctx = ctx.model_copy(
            update={
                "auth": ctx.auth.model_copy(
                    update={"principal_hash": PRINCIPAL_B}
                )
            }
        )
        request = ActionTransactionRequest(
            state_id=fixture.record.header.state_id,
            actions=[action],
        )
        result = fixture.reconciler.reconcile(ctx, request)
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.STATE_NOT_FOUND)

        for reason, expected in (
            (StateMissingReason.NOT_FOUND, ErrorCode.STATE_NOT_FOUND),
            (StateMissingReason.EXPIRED, ErrorCode.STATE_EXPIRED),
            (
                StateMissingReason.WRONG_SERVICE,
                ErrorCode.WRONG_SERVICE_INSTANCE,
            ),
        ):
            with self.subTest(state_missing_reason=reason):
                fixture = ReconcilerFixture(Lane.SEMANTIC)
                fixture.semantic_store.responses["get"] = StateMissing(
                    found=False,
                    reason=reason,
                )

                result = fixture.reconcile([action])

                self.assertIsInstance(result, ReconcileRejected)
                self.assertEqual(result.error.code, expected)

    def test_unexpected_store_record_is_typed_and_logs_redacted_traceback(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        fixture.semantic_store.responses["get"] = StateFound.model_construct(
            found=True,
            record=object(),
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )

        with self.assertLogs(
            "computer_controller.core.reconciler",
            level="ERROR",
        ) as captured:
            result = fixture.reconcile(
                [
                    ClickAction(
                        action="click",
                        target=SemanticRefTarget(ref="@e1"),
                    )
                ]
            )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.INTERNAL_ERROR)
        self.assertFalse(result.error.retryable)
        self.assertEqual(result.error.details.category, "RuntimeError")
        self.assertEqual(
            result.error.details.correlation_id,
            "req_reconciler_test",
        )
        logs = "\n".join(captured.output)
        self.assertIn("request_id=req_reconciler_test", logs)
        self.assertIn("category=RuntimeError", logs)
        self.assertIn("redacted_traceback=", logs)
        self.assertIn("_hydrate_record", logs)
        self.assertNotIn("state store returned an unsupported record", logs)

    def test_wrong_lane_is_rejected_without_route_substitution(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)

        result = fixture.reconcile(
            [
                KeyPressAction(
                    action="key_press",
                    target=FocusedTarget(focused=True),
                    key="enter",
                )
            ]
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        self.assertEqual(result.error.details.capability, "computer.act.visual")
        self.assertEqual(fixture.scheduler.calls, [])

    def test_stale_authoritative_epoch_is_typed(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        fixture.scheduler.responses["inspect_resource_binding"] = (
            lambda key, principal: ResourceAdmissionSnapshot(
                contract_version=1,
                resource_key=key,
                current_epoch=1,
            )
        )
        result = fixture.reconcile(
            [
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ]
        )
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.STATE_STALE)
        self.assertEqual(result.error.details.state_epoch, 0)
        self.assertEqual(result.error.details.current_epoch, 1)

    def test_substituted_authoritative_resource_binding_is_rejected(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        fixture.scheduler.responses["inspect_resource_binding"] = (
            lambda key, principal: ResourceAdmissionSnapshot(
                contract_version=1,
                resource_key=DESKTOP_KEY,
                current_epoch=0,
            )
        )

        result = fixture.reconcile(
            [
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ]
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.RESOURCE_CONFLICT)
        self.assertEqual(
            result.error.details.resource_keys,
            [fixture.record.header.resource_key, DESKTOP_KEY],
        )

    def test_substituted_visual_desktop_binding_is_rejected(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        state_key = fixture.record.header.resource_key

        def binding(key, principal):
            del principal
            return ResourceAdmissionSnapshot(
                contract_version=1,
                resource_key=(state_key if key == state_key else ROOT_KEY),
                current_epoch=0,
            )

        fixture.scheduler.responses["inspect_resource_binding"] = binding

        result = fixture.reconcile(
            [
                ClickAction(
                    action="click",
                    target=VisualPointTarget(
                        point=CoordinatePoint(
                            space=CoordinateSpace.DESKTOP_PX,
                            x=10,
                            y=10,
                        )
                    ),
                )
            ]
        )

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.RESOURCE_CONFLICT)
        self.assertEqual(
            result.error.details.resource_keys,
            [DESKTOP_KEY, ROOT_KEY],
        )

    def test_typed_state_root_binding_and_capability_rejections(self):
        action = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )

        wrong_service = ReconcilerFixture(Lane.SEMANTIC)
        header = wrong_service.record.header.model_copy(
            update={"service_instance_id": "svc_replaced_instance"}
        )
        record = wrong_service.record.model_copy(update={"header": header})
        wrong_service.semantic_store.responses["get"] = StateFound(
            found=True,
            record=record,
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )
        result = wrong_service.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.WRONG_SERVICE_INSTANCE)

        replaced_root = ReconcilerFixture(Lane.SEMANTIC)
        descriptor = replaced_root.root.descriptor.model_copy(
            update={"root_generation": 2}
        )
        replaced_root.root_registry.responses["lookup"] = (
            replaced_root.root.model_copy(update={"descriptor": descriptor})
        )
        result = replaced_root.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.ROOT_GONE)

        inactive_binding = ReconcilerFixture(Lane.SEMANTIC)
        inactive_binding.scheduler.responses["inspect_resource_binding"] = None
        result = inactive_binding.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.RESOURCE_CONFLICT)

        missing_capability = ReconcilerFixture(Lane.SEMANTIC)
        node = missing_capability.record.nodes[0]
        node = node.model_copy(
            update={"public": node.public.model_copy(update={"actions": []})}
        )
        record = missing_capability.record.model_copy(update={"nodes": [node]})
        missing_capability.semantic_store.responses["get"] = StateFound(
            found=True,
            record=record,
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )
        result = missing_capability.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.UNSUPPORTED_CAPABILITY)

    def test_root_provider_and_authoritative_binding_changes_are_typed(self):
        action = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )

        retired = ReconcilerFixture(Lane.SEMANTIC)
        retired.root_registry.responses["lookup"] = retired.root.model_copy(
            update={"lifecycle": RootLifecycle.RETIRED}
        )
        result = retired.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.ROOT_GONE)

        provider_generation = ReconcilerFixture(Lane.SEMANTIC)
        provider_generation.root_registry.responses["lookup"] = (
            provider_generation.root.model_copy(
                update={"provider_generation": 2}
            )
        )
        result = provider_generation.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.ROOT_GONE)

        provider_changed = ReconcilerFixture(Lane.SEMANTIC)
        record = provider_changed.record.model_copy(update={"provider": "other"})
        provider_changed.semantic_store.responses["get"] = StateFound(
            found=True,
            record=record,
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )
        result = provider_changed.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.INVALID_TARGET)

        root_capability = ReconcilerFixture(Lane.SEMANTIC)
        descriptor = root_capability.root.descriptor.model_copy(
            update={
                "capabilities": [
                    capability
                    for capability in root_capability.root.descriptor.capabilities
                    if capability != RootCapability.SEMANTIC_ACTION
                ]
            }
        )
        root_capability.root_registry.responses["lookup"] = (
            root_capability.root.model_copy(update={"descriptor": descriptor})
        )
        result = root_capability.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.UNSUPPORTED_CAPABILITY)

        resource_key = ReconcilerFixture(Lane.SEMANTIC)
        header = resource_key.record.header.model_copy(
            update={"resource_key": "window:synthetic:other:1"}
        )
        record = resource_key.record.model_copy(update={"header": header})
        resource_key.semantic_store.responses["get"] = StateFound(
            found=True,
            record=record,
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )
        result = resource_key.reconcile([action])
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.RESOURCE_CONFLICT)

    def test_stale_worker_generation_is_typed(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        owner = fixture.record.native_look.model_copy(
            update={"owner_worker_generation": 2}
        )
        record = fixture.record.model_copy(update={"native_look": owner})
        fixture.semantic_store.responses["get"] = StateFound(
            found=True,
            record=record,
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )
        result = fixture.reconcile(
            [
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ]
        )
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.NATIVE_LOOK_STALE)

    def test_semantic_worker_snapshot_is_refreshed_for_each_reconciliation(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        generation = {"value": 1}
        calls = []

        def current_worker():
            calls.append(generation["value"])
            return SemanticWorkerSnapshot(
                provider="synthetic",
                slot_id=0,
                generation=generation["value"],
            )

        fixture.reconciler = StrictReconciler(
            semantic_state_store=fixture.semantic_store,
            visual_state_store=fixture.visual_store,
            root_registry=fixture.root_registry,
            scheduler=fixture.scheduler,
            identities=fixture.identities,
            clock=fixture.clock,
            semantic_worker=current_worker,
            visual=visual_snapshot(),
        )
        action = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )

        first = fixture.reconcile([action, action])
        generation["value"] = 2
        second = fixture.reconcile([action])

        self.assertIsInstance(first, ReconcileAccepted)
        self.assertEqual(len(first.plan.actions), 2)
        self.assertIsInstance(second, ReconcileRejected)
        self.assertEqual(second.error.code, ErrorCode.NATIVE_LOOK_STALE)
        self.assertEqual(calls, [1, 2])

    def test_visual_planning_snapshot_is_refreshed_for_each_reconciliation(self):
        fixture = ReconcilerFixture(Lane.VISUAL)
        enabled_keys = {"enter", "control", "s"}
        calls = []

        def current_visual(root):
            calls.append(root.descriptor.root_id)
            return visual_snapshot(valid_keys=enabled_keys)

        fixture.reconciler = StrictReconciler(
            semantic_state_store=fixture.semantic_store,
            visual_state_store=fixture.visual_store,
            root_registry=fixture.root_registry,
            scheduler=fixture.scheduler,
            identities=fixture.identities,
            clock=fixture.clock,
            semantic_worker=SemanticWorkerSnapshot(
                provider="synthetic",
                slot_id=0,
                generation=1,
            ),
            visual=current_visual,
        )
        action = KeyPressAction(
            action="key_press",
            target=FocusedTarget(focused=True),
            key="enter",
        )

        first = fixture.reconcile([action, action])
        enabled_keys.remove("enter")
        second = fixture.reconcile([action])

        self.assertIsInstance(first, ReconcileAccepted)
        self.assertEqual(len(first.plan.actions), 2)
        self.assertIsInstance(second, ReconcileRejected)
        self.assertEqual(second.error.code, ErrorCode.INVALID_TARGET)
        self.assertEqual(
            calls,
            [fixture.root.descriptor.root_id, fixture.root.descriptor.root_id],
        )

    def test_later_phase_requirements_are_rejected_before_acquisition(self):
        action = PressAction(
            action="press",
            target=SemanticRefTarget(ref="@e1"),
            confidence=0.1,
        )
        fixture = ReconcilerFixture(Lane.SEMANTIC)

        result = fixture.reconcile([action])

        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        self.assertEqual(
            result.error.details.capability,
            "verification.low_confidence",
        )
        self.assertEqual(fixture.scheduler.calls, [])

        fixture = ReconcilerFixture(Lane.SEMANTIC)
        request = ActionTransactionRequest(
            state_id=fixture.record.header.state_id,
            actions=[
                PressAction(
                    action="press",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ],
            expect=Expectation(
                all=[
                    RootVerificationCondition(
                        type="root",
                        source="semantic",
                        exists=True,
                    )
                ]
            ),
        )
        result = fixture.reconciler.reconcile(
            context(fixture.clock, lane=Lane.SEMANTIC),
            request,
        )
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        self.assertEqual(
            result.error.details.capability,
            "verification.semantic",
        )
        self.assertEqual(fixture.scheduler.calls, [])

    def test_duplicate_provider_identity_is_ambiguous(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        duplicate = internal_node(2)
        duplicate = duplicate.model_copy(
            update={
                "public": duplicate.public.model_copy(
                    update={"actions": [SemanticActionName.PRESS]}
                ),
                "provider_node_identity": "provider-node-1",
                "native_element_token": "native-element-2",
            }
        )
        record = fixture.record.model_copy(
            update={"nodes": [fixture.record.nodes[0], duplicate]}
        )
        fixture.semantic_store.responses["get"] = StateFound(
            found=True,
            record=record,
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )
        result = fixture.reconcile(
            [
                ClickAction(
                    action="click",
                    target=SemanticRefTarget(ref="@e1"),
                )
            ]
        )
        self.assertIsInstance(result, ReconcileRejected)
        self.assertEqual(result.error.code, ErrorCode.TARGET_AMBIGUOUS)

    def test_repeated_admissions_have_unique_integrity_hashes_and_stable_plans(self):
        action = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        first = fixture.reconcile([action])
        second = fixture.reconcile([action])
        self.assertIsInstance(first, ReconcileAccepted)
        self.assertIsInstance(second, ReconcileAccepted)
        self.assertNotEqual(first.plan.transaction_id, second.plan.transaction_id)
        self.assertNotEqual(first.plan.admission_hash, second.plan.admission_hash)
        second_actions_with_first_transaction = [
            item.model_copy(update={"transaction_id": first.plan.transaction_id})
            for item in second.plan.actions
        ]
        self.assertEqual(first.plan.actions, second_actions_with_first_transaction)
        self.assertEqual(
            first.plan.aggregate_resource_claims,
            second.plan.aggregate_resource_claims,
        )

    def test_admission_integrity_hash_uses_bounded_projection(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        record = semantic_record(
            fixture.clock,
            1,
            look=native_look(0),
            nodes=[fixture.record.nodes[0], internal_node(2)],
            service_instance_id=fixture.service_instance_id,
        )
        fixture.record = record
        fixture.semantic_store.responses["get"] = StateFound(
            found=True,
            record=record,
            readable=True,
            actionable=True,
            invalidation_reasons=[],
        )
        with patch(
            "computer_controller.core.reconciler.canonical_request_hash",
            wraps=canonical_request_hash,
        ) as admission_hash:
            result = fixture.reconcile(
                [
                    ClickAction(
                        action="click",
                        target=SemanticRefTarget(ref="@e1"),
                    )
                ]
            )

        self.assertIsInstance(result, ReconcileAccepted)
        admission_hash.assert_called_once()
        projection = admission_hash.call_args.args[0]
        self.assertEqual(
            result.plan.admission_hash,
            canonical_request_hash(projection),
        )
        self.assertNotIn("base_state", type(projection).model_fields)
        self.assertEqual(projection.base_state_header, record.header)
        self.assertEqual(projection.actions, result.plan.actions)
        self.assertEqual(
            projection.aggregate_resource_claims,
            result.plan.aggregate_resource_claims,
        )
        self.assertNotIn(b"provider-node-2", canonical_request_bytes(projection))

    def test_admission_succeeds_when_the_monotonic_clock_exceeds_json_safe_integers(
        self,
    ):
        # time.monotonic_ns() passes MAX_SAFE_JSON_INTEGER after about 104 days
        # of host uptime. The deadline is 30 s after admission in this fixture,
        # so the first origin puts the deadline exactly on the limit.
        origins = (
            MAX_SAFE_JSON_INTEGER - 30_000_000_000,
            MAX_SAFE_JSON_INTEGER - 30_000_000_000 + 1,
            MAX_SAFE_JSON_INTEGER + 1,
            2**60,
        )
        for origin in origins:
            with self.subTest(origin=origin):
                fixture = ReconcilerFixture(Lane.SEMANTIC, monotonic_ns=origin)

                result = fixture.reconcile(
                    [
                        ClickAction(
                            action="click",
                            target=SemanticRefTarget(ref="@e1"),
                        )
                    ]
                )

                self.assertIsInstance(result, ReconcileAccepted)
                self.assertEqual(
                    result.plan.admission_hash,
                    admission_integrity_hash(result.plan),
                )

    def test_admission_hash_covers_the_request_budget_but_not_the_clock_origin(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        result = fixture.reconcile(
            [ClickAction(action="click", target=SemanticRefTarget(ref="@e1"))]
        )
        self.assertIsInstance(result, ReconcileAccepted)
        plan = result.plan
        shift = 7_000_000_000_000_000

        def with_context(**update):
            return plan.model_copy(
                update={"context": plan.context.model_copy(update=update)}
            )

        moved = with_context(
            admitted_at_monotonic_ns=plan.context.admitted_at_monotonic_ns + shift,
            absolute_deadline_monotonic_ns=(
                plan.context.absolute_deadline_monotonic_ns + shift
            ),
        )
        shortened = with_context(
            absolute_deadline_monotonic_ns=(
                plan.context.absolute_deadline_monotonic_ns - 1
            )
        )
        later_admission = with_context(
            admitted_at_monotonic_ns=plan.context.admitted_at_monotonic_ns + 1
        )

        self.assertEqual(admission_integrity_hash(moved), plan.admission_hash)
        self.assertNotEqual(admission_integrity_hash(shortened), plan.admission_hash)
        self.assertNotEqual(
            admission_integrity_hash(later_admission), plan.admission_hash
        )

    def test_accepted_plan_is_immutable_retention_identity_without_authority(self):
        fixture = ReconcilerFixture(Lane.SEMANTIC)
        action = ClickAction(
            action="click",
            target=SemanticRefTarget(ref="@e1"),
        )

        result = fixture.reconcile([action, action])

        self.assertIsInstance(result, ReconcileAccepted)
        plan = result.plan
        self.assertEqual(
            plan.base_state.header.state_id,
            fixture.record.header.state_id,
        )
        self.assertEqual(plan.base_state.header.lane, Lane.SEMANTIC)
        self.assertEqual(plan.base_state.semantic, fixture.record)
        self.assertEqual(
            [item.successor_policy.create for item in plan.actions],
            [False, True],
        )
        self.assertTrue(
            all(
                claim.mode == LeaseMode.WRITE
                and claim.epoch_policy == EpochPolicy.EQUAL
                for claim in plan.aggregate_resource_claims
            )
        )
        self.assertEqual(
            [claim.resource_key for claim in plan.aggregate_resource_claims],
            sorted(claim.resource_key for claim in plan.aggregate_resource_claims),
        )
        with self.assertRaises(ValidationError):
            plan.admission_hash = "0" * 64
        with self.assertRaises(TypeError):
            plan.actions.append(plan.actions[0])

        self.assertEqual(
            [call.method for call in fixture.semantic_store.calls],
            ["get"],
        )
        self.assertEqual(
            [call.method for call in fixture.visual_store.calls],
            ["get"],
        )
        self.assertEqual(
            [call.method for call in fixture.root_registry.calls],
            ["lookup"],
        )
        self.assertEqual(
            {call.method for call in fixture.scheduler.calls},
            {"inspect_resource_binding"},
        )


if __name__ == "__main__":
    unittest.main()
