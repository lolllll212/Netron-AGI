"""A2A v1.0 Agent Card using the official protobuf model."""


def agent_card(base_url="http://127.0.0.1:8766", *, require_key=False):
    from a2a.types import (
        AgentCapabilities,
        AgentCard,
        AgentInterface,
        AgentSkill,
        APIKeySecurityScheme,
        SecurityScheme,
    )

    base = base_url.rstrip("/")
    card = AgentCard(
        name="Netron-AGI",
        description="Local thermodynamic governance for verified code changes",
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[
            AgentInterface(url=base + "/rpc", protocol_binding="JSONRPC", protocol_version="1.0"),
            AgentInterface(url=base, protocol_binding="HTTP+JSON", protocol_version="1.0"),
        ],
        default_input_modes=["application/json", "text/plain"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(id=name, name=name, description=description, tags=["governance", "offline"])
            for name, description in [
                ("governed-code-repair", "Verify supplied edits before committing a patch"),
                ("entanglement-audit", "Measure repository coupling without writes"),
                (
                    "counterfactual-branch-race",
                    "Verify candidate patches on isolated copies and select a green winner",
                ),
            ]
        ],
    )
    if require_key:
        card.security_schemes["localKey"].CopyFrom(
            SecurityScheme(
                api_key_security_scheme=APIKeySecurityScheme(location="header", name="X-Netron-Key")
            )
        )
        from a2a.types import SecurityRequirement

        requirement = SecurityRequirement()
        requirement.schemes["localKey"].list.extend([])
        card.security_requirements.append(requirement)
    return card
