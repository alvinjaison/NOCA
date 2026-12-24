"""Coordinator and reconciler internal planning contracts."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from .actions import Action, ActionTransactionRequest
from .base import CONTRACT_VERSION, UNSET, Omittable, StrictModel, UnsetType
from .errors import ErrorObject
from .envelopes import WarningObject
from .outcomes import ActionTransactionData, CleanupResult
from .roots import RootDescriptor
from .scalars import (
    AuthContext,
    ElementRef,
    IntPoint,
    IdempotencyKey,
    JsonSafeObject,
    Lane,
    MouseButton,
    Point,
    RecordingId,
    Rect,
    RequestId,
    RootId,
    RunId,
    Sha256Hex,
    StateId,
    Timestamp,
    TransactionId,
)
from .scheduler import ResourceClaim
from .serialization import canonical_request_hash
from .states import SemanticActionName, StateHeader
from .stores import (
    NativeLookOwner,
    RootLifecycle,
    RootRecord,
    SemanticStateRecord,
    VisualStateRecord,
)
from .targets import VisualPointerTarget
from .verifier import VerifierJob


class RequestContext(StrictModel):
    contract_version: Literal[1]
    request_id: RequestId
    route: Annotated[str, Field(min_length=1, max_length=256)]
    admitted_at_wall: Timestamp
    admitted_at_monotonic_ns: Annotated[int, Field(ge=1)]
    absolute_deadline_monotonic_ns: Annotated[int, Field(ge=1)]
    auth: AuthContext
    run_id: Omittable[RunId] = Field(default_factory=lambda: UNSET)
    idempotency_key: Omittable[IdempotencyKey] = Field(default_factory=lambda: UNSET)
    trace_id: Annotated[str, Field(min_length=16, max_length=128)]
    cancellation_id: Annotated[str, Field(min_length=1, max_length=128)]


class HeldKey(StrictModel):
    key: Annotated[str, Field(min_length=1, max_length=64)]
    backend: Annotated[str, Field(min_length=1, max_length=64)]
    desktop_resource_key: Annotated[str, Field(min_length=1, max_length=512)]
    acquired_at: Timestamp


class HeldButton(StrictModel):
    button: MouseButton
    backend: Annotated[str, Field(min_length=1, max_length=64)]
    desktop_resource_key: Annotated[str, Field(min_length=1, max_length=512)]
    acquired_at: Timestamp


class InternalExecutionOwner(StrictModel):
    owner_id: Annotated[str, Field(min_length=1, max_length=128)]
    principal_hash: Annotated[str, Field(min_length=16, max_length=128)]
    run_id: Omittable[RunId] = Field(default_factory=lambda: UNSET)
    active_transaction_ids: Annotated[list[TransactionId], Field(max_length=100)]
    held_keys: Annotated[list[HeldKey], Field(max_length=128)]
    held_buttons: Annotated[list[HeldButton], Field(max_length=3)]
    queue_count: Annotated[int, Field(ge=0)]
    recording_ids: Annotated[list[RecordingId], Field(max_length=100)]
    created_at: Timestamp
    last_activity_at: Timestamp
    cleanup_deadline_monotonic_ns: Omittable[Annotated[int, Field(ge=1)]] = Field(default_factory=lambda: UNSET)


class HydratedState(StrictModel):
    header: StateHeader
    principal_hash: Annotated[str, Field(min_length=16, max_length=128)]
    root: RootRecord
    semantic: Omittable[SemanticStateRecord] = Field(default_factory=lambda: UNSET)
    visual: Omittable[VisualStateRecord] = Field(default_factory=lambda: UNSET)
    readable: bool
    actionable: bool
    invalidation_reasons: Annotated[list[Annotated[str, Field(min_length=1, max_length=128)]], Field(max_length=32)]

    @model_validator(mode="after")
    def one_lane_record(self):
        semantic = not isinstance(self.semantic, UnsetType)
        visual = not isinstance(self.visual, UnsetType)
        if semantic == visual:
            raise ValueError("hydrated state requires exactly one lane record")
        if semantic != (self.header.lane == Lane.SEMANTIC):
            raise ValueError("hydrated record must match header lane")
        record = self.semantic if semantic else self.visual
        if record.header != self.header:
            raise ValueError("hydrated record header must match the selected header")
        if record.principal_hash != self.principal_hash:
            raise ValueError("hydrated record principal must match the selected principal")
        if self.root.principal_hash != self.principal_hash:
            raise ValueError("hydrated root principal must match the selected principal")
        if self.root.service_instance_id != self.header.service_instance_id:
            raise ValueError("hydrated root service must match the selected state")
        if (
            self.root.descriptor.root_id != self.header.root_id
            or self.root.descriptor.root_generation != self.header.root_generation
        ):
            raise ValueError("hydrated root identity must match the selected state")
        if self.root.lifecycle != RootLifecycle.ACTIVE:
            raise ValueError("hydrated execution roots must be active")
        if semantic and self.semantic.provider != self.root.descriptor.provider:
            raise ValueError("hydrated semantic provider must match the selected root")
        return self


class GroundedSemanticTarget(StrictModel):
    kind: Literal["semantic"]
    state_id: StateId
    ref: ElementRef
    root_id: RootId
    provider: Annotated[str, Field(min_length=1, max_length=64)]
    provider_node_identity: Annotated[str, Field(min_length=1, max_length=512)]
    native_element_token: Omittable[Annotated[str, Field(min_length=1, max_length=256)]] = Field(default_factory=lambda: UNSET)
    look_owner: Omittable[NativeLookOwner] = Field(default_factory=lambda: UNSET)
    advertised_actions: Annotated[list[SemanticActionName], Field(max_length=64)]


class GroundedVisualTarget(StrictModel):
    kind: Literal["visual"]
    state_id: StateId
    source_target: VisualPointerTarget
    model_point: Omittable[Point] = Field(default_factory=lambda: UNSET)
    capture_point: Point
    desktop_point: IntPoint
    root_id: RootId
    captured_root_bounds: Rect
    expected_hit_root_id: Omittable[RootId] = Field(default_factory=lambda: UNSET)


class GroundedFocusTarget(StrictModel):
    focused_window: Omittable[Annotated[str, Field(min_length=1, max_length=1024)]] = Field(default_factory=lambda: UNSET)
    kind: Literal["focus"]
    state_id: StateId
    root_id: RootId
    expected_active_root_id: RootId


class GroundedRootTarget(StrictModel):
    kind: Literal["root"]
    state_id: StateId
    root_id: RootId


class GroundedDragTarget(StrictModel):
    kind: Literal["drag"]
    state_id: StateId
    root_id: RootId
    start: GroundedVisualTarget
    end: GroundedVisualTarget

    @model_validator(mode="after")
    def endpoints_match_drag_state_and_root(self):
        for endpoint in (self.start, self.end):
            if (
                endpoint.state_id != self.state_id
                or endpoint.root_id != self.root_id
            ):
                raise ValueError("drag endpoints must match the drag state and root")
        return self


GroundedTarget = Annotated[
    Union[
        GroundedSemanticTarget,
        GroundedVisualTarget,
        GroundedFocusTarget,
        GroundedRootTarget,
        GroundedDragTarget,
    ],
    Field(discriminator="kind"),
]


class PreconditionKind(str, Enum):
    EPOCH = "epoch"
    ROOT_EXISTS = "root_exists"
    ROOT_VISIBLE = "root_visible"
    ROOT_NOT_MINIMIZED = "root_not_minimized"
    GEOMETRY = "geometry"
    INSIDE_ROOT = "inside_root"
    HIT_TEST = "hit_test"
    NOT_OCCLUDED = "not_occluded"
    FOCUS_OWNER = "focus_owner"
    CAPABILITY = "capability"
    POLICY = "policy"


class PreconditionPhase(str, Enum):
    RECONCILE = "reconcile"
    UNDER_INPUT_LOCK = "under_input_lock"
    PROVIDER = "provider"


class PreconditionStatus(str, Enum):
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"


class PreconditionCheck(StrictModel):
    kind: PreconditionKind
    phase: PreconditionPhase
    required: bool
    status: PreconditionStatus
    failure_code: Omittable[Annotated[str, Field(min_length=1, max_length=64)]] = Field(default_factory=lambda: UNSET)
    safe_details: Omittable[JsonSafeObject] = Field(default_factory=lambda: UNSET)


class SuccessorReason(str, Enum):
    MUTATION = "mutation"
    EXPLICIT_EXPECTATION = "explicit_expectation"
    LOW_CONFIDENCE = "low_confidence"
    NONE = "none"


class SuccessorPolicy(StrictModel):
    create: bool
    lane: Lane
    reason: SuccessorReason
    max_nodes: Omittable[Annotated[int, Field(ge=1, le=5_000)]] = Field(default_factory=lambda: UNSET)
    include_diff: bool


class ActionExecutionPlan(StrictModel):
    contract_version: Literal[1]
    transaction_id: TransactionId
    action_index: Annotated[int, Field(ge=0, le=19)]
    normalized_action: Action
    lane: Lane
    grounded_target: Omittable[GroundedTarget] = Field(default_factory=lambda: UNSET)
    execution_path: Annotated[str, Field(min_length=1, max_length=128)]
    provider: Annotated[str, Field(min_length=1, max_length=64)]
    resource_claims: Annotated[list[ResourceClaim], Field(min_length=1, max_length=32)]
    physical_input_required: bool
    preconditions: Annotated[list[PreconditionCheck], Field(max_length=32)]
    verifier_job: Omittable[VerifierJob] = Field(default_factory=lambda: UNSET)
    mutation: bool
    successor_policy: SuccessorPolicy

    @model_validator(mode="after")
    def lane_and_target_are_coherent(self):
        if self.successor_policy.lane != self.lane:
            raise ValueError("successor policy lane must match the action lane")
        semantic_target = isinstance(self.grounded_target, GroundedSemanticTarget)
        if not isinstance(self.grounded_target, UnsetType):
            if semantic_target != (self.lane == Lane.SEMANTIC):
                raise ValueError("grounded target kind must match the action lane")
        return self


class AdmissionIntegrityProjection(StrictModel):
    """Bounded fields covered by one accepted plan's admission hash."""

    contract_version: Literal[1]
    context: RequestContext
    transaction_id: TransactionId
    base_state_header: StateHeader
    actions: Annotated[list[ActionExecutionPlan], Field(min_length=1, max_length=20)]
    aggregate_resource_claims: Annotated[
        list[ResourceClaim],
        Field(min_length=1, max_length=64),
    ]


class TransactionExecutionPlan(StrictModel):
    contract_version: Literal[1]
    context: RequestContext
    transaction_id: TransactionId
    base_state: HydratedState
    actions: Annotated[list[ActionExecutionPlan], Field(min_length=1, max_length=20)]
    batch_verifier_job: Omittable[VerifierJob] = Field(default_factory=lambda: UNSET)
    aggregate_resource_claims: Annotated[list[ResourceClaim], Field(min_length=1, max_length=64)]
    admission_hash: Sha256Hex

    @model_validator(mode="after")
    def admission_snapshot_is_coherent(self):
        if self.context.auth.principal_hash != self.base_state.principal_hash:
            raise ValueError("plan principal must match the hydrated state")
        expected_indices = list(range(len(self.actions)))
        if [item.action_index for item in self.actions] != expected_indices:
            raise ValueError("action indices must be contiguous and ordered")
        for item in self.actions:
            if item.transaction_id != self.transaction_id:
                raise ValueError("action transaction_id must match the plan")
            if item.lane != self.base_state.header.lane:
                raise ValueError("action lane must match the hydrated state")
            if isinstance(item.grounded_target, UnsetType):
                raise ValueError("accepted actions require a grounded target")
            if (
                item.grounded_target.state_id != self.base_state.header.state_id
                or item.grounded_target.root_id != self.base_state.header.root_id
            ):
                raise ValueError("grounded target must match the hydrated state and root")
            if item.provider != self.base_state.root.descriptor.provider:
                raise ValueError("action provider must match the hydrated root")

        aggregate_by_key: dict[str, ResourceClaim] = {}
        for item in self.actions:
            seen_action_keys: set[str] = set()
            for claim in item.resource_claims:
                if claim.resource_key in seen_action_keys:
                    raise ValueError("action resource claims must be unique")
                seen_action_keys.add(claim.resource_key)
                previous = aggregate_by_key.get(claim.resource_key)
                if previous is not None and previous != claim:
                    raise ValueError("action resource claims must not conflict")
                aggregate_by_key[claim.resource_key] = claim
        expected_aggregate = [aggregate_by_key[key] for key in sorted(aggregate_by_key)]
        if list(self.aggregate_resource_claims) != expected_aggregate:
            raise ValueError("aggregate claims must be the exact ordered action union")

        if self.admission_hash != admission_integrity_hash(self):
            raise ValueError("admission hash does not match the accepted plan")
        return self


def admission_hash_context(context: RequestContext) -> RequestContext:
    """Return ``context`` with its monotonic stamps rebased for hashing.

    The admission hash is canonicalized as RFC 8785 JSON, which rejects
    integers above ``MAX_SAFE_JSON_INTEGER``. The absolute monotonic stamps are
    nanosecond readings of a host clock whose origin is arbitrary, and they pass
    that limit after about 104 days of host uptime. Hashing them raw makes every
    admission fail from then on.

    Only the distance between the stamps is meaningful to the plan, so shift
    both by the same amount until the earlier one is 1. The result stays a valid
    context, keeps the exact request budget under the hash, and is bounded by
    the request deadline instead of by host uptime. The admission hash is only
    computed and checked inside one process, so the clock origin is not needed
    for the comparison.
    """

    shift = (
        min(context.admitted_at_monotonic_ns, context.absolute_deadline_monotonic_ns)
        - 1
    )
    return context.model_copy(
        update={
            "admitted_at_monotonic_ns": context.admitted_at_monotonic_ns - shift,
            "absolute_deadline_monotonic_ns": (
                context.absolute_deadline_monotonic_ns - shift
            ),
        }
    )


def admission_integrity_hash(plan: TransactionExecutionPlan) -> str:
    """Recompute the bounded immutable admission hash for an execution plan."""

    return canonical_request_hash(
        AdmissionIntegrityProjection(
            contract_version=plan.contract_version,
            context=admission_hash_context(plan.context),
            transaction_id=plan.transaction_id,
            base_state_header=plan.base_state.header,
            actions=list(plan.actions),
            aggregate_resource_claims=list(plan.aggregate_resource_claims),
        )
    )


class ReconcileAccepted(StrictModel):
    accepted: Literal[True]
    plan: TransactionExecutionPlan


class ReconcileRejected(StrictModel):
    accepted: Literal[False]
    error: ErrorObject


ReconcileResult = Annotated[
    Union[ReconcileAccepted, ReconcileRejected], Field(discriminator="accepted")
]


class CoordinatorCompleted(StrictModel):
    """A fully assembled transaction result plus non-fatal warnings."""

    completed: Literal[True]
    data: ActionTransactionData
    warnings: Annotated[list[WarningObject], Field(max_length=100)]


class CoordinatorRejected(StrictModel):
    """A typed terminal failure when no complete action result was assembled.

    Ordinary coordinator rejections occur before the first action boundary. A
    supervising idempotency owner may instead use this shape with explicit
    uncertainty details and unknown cleanup when its execution boundary cannot
    be recovered safely.
    """

    completed: Literal[False]
    error: ErrorObject
    cleanup: CleanupResult
    warnings: Annotated[list[WarningObject], Field(max_length=100)]


CoordinatorExecutionResult = Annotated[
    Union[CoordinatorCompleted, CoordinatorRejected],
    Field(discriminator="completed"),
]
