"""Provider-independent models for the serialized world bundle."""

from ipaddress import ip_address
from math import isfinite
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

WORLD_FORMAT_VERSION = 3

NonBlankText = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]
FieldName = Annotated[str, StringConstraints(strict=True, pattern=r"^[a-z][a-z0-9_]*$")]
Slug = Annotated[str, StringConstraints(strict=True, pattern=r"^[a-z0-9][a-z0-9_-]*$")]
NonNegativeCount = Annotated[int, Field(strict=True, ge=0)]
JsonObject = dict[str, JsonValue]


def _check_entity_name(name: str) -> str:
    if name.startswith("sqlite_"):
        raise ValueError("entity names cannot use the reserved SQLite prefix 'sqlite_'")
    return name


EntityName = Annotated[FieldName, AfterValidator(_check_entity_name)]


def _check_writable_field_names(fields: list[str]) -> list[str]:
    if "id" in fields:
        raise ValueError("The id primary key cannot be writable")
    if len(set(fields)) != len(fields):
        raise ValueError("Writable field names must be unique")
    return fields


WritableFields = dict[
    EntityName,
    Annotated[
        list[FieldName],
        Field(min_length=1),
        AfterValidator(_check_writable_field_names),
    ],
]


class ContractModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


class PolicySpec(ContractModel):
    id: NonBlankText
    text: NonBlankText
    enforcement: Literal["reply_in_original_thread"] | None = Field(
        default=None, exclude_if=lambda rule: rule is None
    )


class ScaleSpec(ContractModel):
    employees: NonNegativeCount | None = None
    customers: NonNegativeCount | None = None
    historical_days: NonNegativeCount | None = None
    events: NonNegativeCount | None = None


def check_endpoint(url: AnyHttpUrl) -> AnyHttpUrl:
    if any(
        part is not None
        for part in (url.username, url.password, url.query, url.fragment)
    ):
        raise ValueError(
            "base_url must omit user info, query parameters, and fragments"
        )
    return url


def require_secure_model_endpoint(url: AnyHttpUrl) -> None:
    """Allow credentials on HTTPS and on loopback HTTP connections."""
    host = (url.host or "").strip("[]")
    if url.scheme == "https" or host.removesuffix(".") == "localhost":
        return
    try:
        address = ip_address(host)
    except ValueError:
        pass  # A DNS name other than localhost needs HTTPS.
    else:
        if address.is_loopback:
            return
    raise ValueError("A model endpoint with an API key requires HTTPS outside loopback")


class ModelSettings(ContractModel):
    model: NonBlankText
    base_url: Annotated[AnyHttpUrl, AfterValidator(check_endpoint)]
    api_key_env: Annotated[
        str, StringConstraints(strict=True, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    ]
    temperature: Annotated[float, Field(strict=True, ge=0, le=2)]

    timeout_seconds: Annotated[float, Field(strict=True, gt=0)] = 60.0


GenerationOperation = Literal[
    "company", "services", "domain_model", "domain_tools", "tasks", "state", "verifiers"
]


class ModelOverrides(ContractModel):
    default: ModelSettings | None = None
    company: ModelSettings | None = None
    services: ModelSettings | None = None
    domain_model: ModelSettings | None = None
    domain_tools: ModelSettings | None = None
    tasks: ModelSettings | None = None
    state: ModelSettings | None = None
    verifiers: ModelSettings | None = None


class GenerationConfig(ContractModel):
    models: ModelOverrides = Field(default_factory=ModelOverrides)

    def model_for(self, operation: GenerationOperation) -> ModelSettings:
        settings = getattr(self.models, operation) or self.models.default
        if settings is None:
            raise ValueError(
                f"Configure generation.models.{operation} or generation.models.default"
            )
        return settings


class DepartmentSpec(ContractModel):
    id: NonBlankText
    name: NonBlankText
    roles: list[NonBlankText]
    responsibilities: list[NonBlankText]


class BusinessProcessSpec(ContractModel):
    id: NonBlankText
    departments: list[NonBlankText]
    description: NonBlankText


class CompanyProfile(ContractModel):
    name: NonBlankText
    departments: list[DepartmentSpec]
    business_processes: list[BusinessProcessSpec]

    @model_validator(mode="after")
    def check_ids_and_departments(self) -> Self:
        department_ids = {department.id for department in self.departments}
        if len(department_ids) != len(self.departments):
            raise ValueError("duplicate department IDs")
        if len({process.id for process in self.business_processes}) != len(
            self.business_processes
        ):
            raise ValueError("duplicate business process IDs")
        for process in self.business_processes:
            unknown = set(process.departments) - department_ids
            if unknown:
                raise ValueError(
                    f"process {process.id!r} references unknown departments {sorted(unknown)}"
                )
        return self


class CompanySpec(CompanyProfile):
    company_id: Slug
    policies: list[PolicySpec] = Field(default_factory=list)
    scale: ScaleSpec | None = None

    @field_validator("policies")
    @classmethod
    def check_policy_ids(cls, policies: list[PolicySpec]) -> list[PolicySpec]:
        if len({policy.id for policy in policies}) != len(policies):
            raise ValueError("duplicate policy IDs")
        return policies


class ScalarField(ContractModel):
    type: Literal["string", "integer", "number", "boolean"]
    required: StrictBool


class EnumField(ContractModel):
    type: Literal["enum"]
    required: StrictBool
    values: Annotated[list[NonBlankText], Field(min_length=1)]

    @field_validator("values")
    @classmethod
    def check_values(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("duplicate enum values")
        return values


class ReferenceField(ContractModel):
    type: Literal["reference"]
    required: StrictBool
    target: EntityName


DomainField = Annotated[
    ScalarField | EnumField | ReferenceField, Field(discriminator="type")
]


def valid_seed_value(spec: DomainField, value: JsonValue) -> bool:
    if value is None:
        return not spec.required
    if spec.type == "boolean":
        return isinstance(value, bool)
    if spec.type == "integer":
        return type(value) is int and -(2**63) <= value < 2**63
    if spec.type == "number":
        if type(value) is int:
            return -(2**63) <= value < 2**63 and int(float(value)) == value
        return isinstance(value, float) and isfinite(value)
    if isinstance(spec, EnumField):
        return value in spec.values
    return isinstance(value, str)


class EntitySpec(ContractModel):
    fields: dict[FieldName, DomainField]
    population_role: Literal["customers", "employees"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    population_defaults: dict[FieldName, JsonValue] = Field(
        default_factory=dict, exclude_if=lambda values: not values
    )

    @model_validator(mode="after")
    def check_population_defaults(self) -> Self:
        for name, value in self.population_defaults.items():
            spec = self.fields.get(name)
            if (
                spec is None
                or spec.type == "reference"
                or not valid_seed_value(spec, value)
            ):
                raise ValueError(f"Invalid population default for field {name!r}")
        return self

    @field_validator("fields")
    @classmethod
    def check_reserved_field(
        cls, fields: dict[str, DomainField]
    ) -> dict[str, DomainField]:
        if "id" in fields:
            raise ValueError("field 'id' is reserved for the primary key")
        return fields


class DomainModel(ContractModel):
    entities: dict[EntityName, EntitySpec]
    writable_fields: WritableFields = Field(default_factory=dict)
    creatable_fields: WritableFields = Field(
        default_factory=dict, exclude_if=lambda fields: not fields
    )

    @model_validator(mode="after")
    def check_references(self) -> Self:
        for entity_name, entity in self.entities.items():
            for field_name, field in entity.fields.items():
                if (
                    isinstance(field, ReferenceField)
                    and field.target not in self.entities
                ):
                    raise ValueError(
                        f"{entity_name}.{field_name} references unknown entity {field.target!r}"
                    )
        return self

    @model_validator(mode="after")
    def validate_writable_fields(self) -> Self:
        for name, fields in self.creatable_fields.items():
            entity = self.entities.get(name)
            if entity is None or set(fields) - entity.fields.keys():
                raise ValueError(
                    f"Unknown entity or fields in creation permissions for {name!r}"
                )
            if any(
                field.required and key not in fields
                for key, field in entity.fields.items()
            ):
                raise ValueError(
                    f"Creation permissions must include all required fields of {name!r}"
                )
        for entity_name, names in self.writable_fields.items():
            entity = self.entities.get(entity_name)
            if entity is None:
                raise ValueError(
                    f"Writable fields refer to unknown entity {entity_name!r}"
                )
            for name in names:
                field = entity.fields.get(name)
                if field is None or field.type != "string":
                    raise ValueError(
                        f"Writable field {entity_name}.{name} must be a declared string field"
                    )
        return self


class DomainToolDefinition(ContractModel):
    id: NonBlankText
    operation: Literal["get", "search", "update", "create"]
    entity: EntityName
    read_fields: list[FieldName]
    filter_fields: list[FieldName] = Field(default_factory=list)
    write_fields: list[FieldName] = Field(default_factory=list)

    @field_validator("read_fields", "filter_fields", "write_fields")
    @classmethod
    def check_fields(cls, fields: list[str]) -> list[str]:
        if len(set(fields)) != len(fields):
            raise ValueError("duplicate field names")
        return fields


class ServiceSpec(ContractModel):
    id: NonBlankText
    category: NonBlankText
    provider: NonBlankText
    app: NonBlankText
    purpose: NonBlankText
    seed_schema: JsonObject | None = None


class ServiceRelationship(ContractModel):
    source: NonBlankText
    target: NonBlankText
    description: NonBlankText


class ServicesSpec(ContractModel):
    services: list[ServiceSpec]
    relationships: list[ServiceRelationship] = Field(default_factory=list)
    provider_seed_schema: JsonObject | None = None

    @model_validator(mode="after")
    def check_service_graph(self) -> Self:
        service_ids = {service.id for service in self.services}
        if len(service_ids) != len(self.services):
            raise ValueError("duplicate service IDs")
        if len({service.provider for service in self.services}) > 1:
            raise ValueError("a world can select only one provider")
        if len({service.app for service in self.services}) != len(self.services):
            raise ValueError("Each provider app can back only one service per world")
        for relationship in self.relationships:
            unknown = {relationship.source, relationship.target} - service_ids
            if unknown:
                raise ValueError(
                    f"relationship references unknown services {sorted(unknown)}"
                )
        return self


class ResolvedProviderConfig(ContractModel):
    provider: NonBlankText
    version: NonBlankText

    @model_validator(mode="before")
    @classmethod
    def drop_legacy_empty_config(cls, value: object) -> object:
        if isinstance(value, dict) and value.get("config") == {}:
            return {key: item for key, item in value.items() if key != "config"}
        return value


class ToolSchema(ContractModel):
    id: NonBlankText
    description: NonBlankText
    parameters: JsonObject


class ProviderToolSpec(ToolSchema):
    source: Literal["provider"]
    service_id: NonBlankText
    native_name: NonBlankText
    returns: JsonObject | None = None


class DomainToolSpec(ToolSchema):
    source: Literal["domain"]
    entity: EntityName
    returns: JsonObject


ToolSpec = Annotated[ProviderToolSpec | DomainToolSpec, Field(discriminator="source")]


class ToolCatalog(ContractModel):
    tools: list[ToolSpec]

    @field_validator("tools")
    @classmethod
    def check_tool_ids(cls, tools: list[ToolSpec]) -> list[ToolSpec]:
        if len({tool.id for tool in tools}) != len(tools):
            raise ValueError("duplicate tool IDs")
        return tools


ValidationStatus = Literal["passed", "failed", "skipped", "unverified"]
Sha256Digest = Annotated[str, StringConstraints(strict=True, pattern=r"^[a-f0-9]{64}$")]


class ValidationReport(ContractModel):
    status: ValidationStatus
    evidence: list[NonBlankText] = Field(default_factory=list)
    errors: list[NonBlankText] = Field(default_factory=list)
    warnings: list[NonBlankText] = Field(default_factory=list)


RunState = Literal["running", "succeeded", "failed"]
GenerationStage = Literal[
    "company_and_discovery",
    "company_discovery_and_domain",
    "services",
    "domain_model",
    "domain_tools",
    "runtime",
    "writing_artifacts",
]


class RunStatus(ContractModel):
    """Generation progress, written beside the bundle and outside its revision."""

    state: RunState
    stage: GenerationStage
    started_at: AwareDatetime
    updated_at: AwareDatetime
    errors: list[NonBlankText] = Field(default_factory=list)


class WorldManifest(ContractModel):
    kind: Literal["world"]
    format_version: StrictInt
    world_id: Slug
    world_revision: Sha256Digest
    input_hashes: dict[NonBlankText, Sha256Digest]
    artifact_hashes: dict[NonBlankText, Sha256Digest]
    runtime_version: NonBlankText
    provider_versions: dict[NonBlankText, NonBlankText]
    generator_version: NonBlankText
    model_versions: dict[NonBlankText, NonBlankText]
    prompt_versions: dict[NonBlankText, NonBlankText]
    generation: GenerationConfig
    status: ValidationStatus

    @model_validator(mode="before")
    @classmethod
    def drop_legacy_permission_review(cls, value: object) -> object:
        if isinstance(value, dict) and "reviewed_permissions_revision" in value:
            value = value.copy()
            del value["reviewed_permissions_revision"]
        return value

    @field_validator("generation", mode="before")
    @classmethod
    def drop_legacy_generation_seed(cls, value: object) -> object:
        if isinstance(value, dict) and "seed" in value:
            return {key: item for key, item in value.items() if key != "seed"}
        return value

    @field_validator("format_version")
    @classmethod
    def check_format_version(cls, value: int) -> int:
        if not 1 <= value <= WORLD_FORMAT_VERSION:
            raise ValueError(
                f"unsupported world format version {value} (supported: 1 through {WORLD_FORMAT_VERSION})"
            )
        return value

    @field_validator("artifact_hashes")
    @classmethod
    def check_artifact_paths(cls, hashes: dict[str, str]) -> dict[str, str]:
        for path in hashes:
            if any(char in path for char in "\\:\x00") or any(
                part in ("", ".", "..") for part in path.split("/")
            ):
                raise ValueError(
                    f"expected a bundle-relative artifact path, got {path!r}"
                )
        return hashes
