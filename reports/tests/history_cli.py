"""End-to-end history checks. Run with the report executable and history plugin."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


STATUSES = ("success", "failed", "invalid")


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-8), (actual, expected)


def history(control, materials, point, values, units="MPa", **options):
    return {
        "schema_version": 1,
        "control": control,
        "units": {"time": "s", "strain": "1", "stress": units},
        "model": {"materials": materials},
        "point": point,
        "steps": [{"time": time, "value": value} for time, value in values],
        **options,
    }


def shear(value):
    return [0, 0, 0, value, 0, 0]


def check_elastic(run):
    bulk, shear_modulus = 5000, 2000
    young = 9 * bulk * shear_modulus / (3 * bulk + shear_modulus)
    poisson = (3 * bulk - 2 * shear_modulus) / (2 * (3 * bulk + shear_modulus))
    components = ["33", "22", "23", "12", "13"]
    doc = history(
        "mixed",
        [{"type": "external_strain_source", "name": "strain"},
         {"type": "linear_elasticity", "name": "elastic", "strain_producer_name": "strain",
          "K": bulk, "G": shear_modulus}],
        {"strain_source": "strain", "stress_source": "elastic"},
        [(1, [0.002, 0, 0, 0, 0, 0]), (2, [-0.001, 0, 0, 0, 0, 0])],
        stress_components=components,
    )
    result = run(doc)
    assert len(result["steps"]) == 2, result
    for row, step in zip(result["steps"], doc["steps"]):
        axial = step["value"][0]
        assert row["converged"] and row["iterations"] == 1, row
        for actual, expected in zip(row["strain"], [axial, -poisson * axial, -poisson * axial, 0, 0, 0]):
            close(actual, expected)
        for actual, expected in zip(row["stress"], [young * axial, 0, 0, 0, 0, 0]):
            close(actual, expected)
        close(row["tangent"][0][0], bulk + 4 * shear_modulus / 3)
        assert row["state"] is row["yield"] is row["return_map_iterations"] is None, row

    prefix = run(dict(doc, steps=doc["steps"][:1]))
    checkpoint = prefix["checkpoint"]
    assert checkpoint["identity"]["stress_components"] == components, checkpoint
    assert checkpoint["value"] == doc["steps"][0]["value"], checkpoint
    resumed = dict(doc, steps=doc["steps"][1:], checkpoint=checkpoint)
    replay = run(resumed)
    assert replay["steps"] == result["steps"][1:] and replay["checkpoint"] == result["checkpoint"], replay
    for changed in [components[::-1], ["22", "33"]]:
        invalid = run(dict(resumed, stress_components=changed), 2)
        assert "checkpoint conflicts" in invalid["error"], invalid

    materials = doc["model"]["materials"]
    overflow = dict(doc, model={"materials": [materials[0], dict(materials[1], K=1e308)]},
                    point=dict(doc["point"], max_iter=0))
    failed = run(overflow, 1)
    assert failed["failed_attempt"]["iterations"] == 0, failed
    assert len(failed["failed_attempt"]["strain"]) == len(failed["failed_attempt"]["stress"]) == 6, failed


def check_j2(run):
    bulk, shear_modulus, yield_stress, hardening = 5000, 2000, 10, 500
    model = [
        {"type": "external_strain_source", "name": "strain"},
        {"type": "local_newton", "name": "solver"},
        {"type": "linear_isotropic_hardening", "name": "hardening", "source": "j2",
         "K": hardening},
        {"type": "j2_plasticity", "name": "j2", "strain_source": "strain",
         "solver_source": "solver", "hardening_source": "hardening",
         "K": bulk, "G": shear_modulus, "sigma_0": yield_stress},
    ]
    outputs = ["state", "tangent", "yield", "return_map_iterations", "dissipation"]
    strain = [0.001, 0.008, 0.006, -0.008, -0.006]
    root3 = math.sqrt(3)
    plastic = accumulated = 0.0
    expected = []
    for total in strain:
        trial = 2 * shear_modulus * (total - plastic)
        increment = max(0, root3 * abs(trial) - yield_stress - hardening * accumulated)
        increment /= 3 * shear_modulus + hardening
        accumulated += increment
        plastic += math.copysign(root3 / 2 * increment, trial)
        stress = 2 * shear_modulus * (total - plastic)
        expected.append((total, stress, plastic, accumulated, increment > 0))

    def document(control, targets, **options):
        return history(
            control, model, {"strain_source": "strain", "stress_source": "j2"},
            [(time, shear(target)) for time, target in enumerate(targets, 1)],
            outputs=outputs, **options,
        )

    stresses = [row[1] for row in expected]
    for control, targets in [("strain", strain), ("stress", stresses), ("mixed", stresses)]:
        mixed = control == "mixed"
        normal_strain = 0.0001 if mixed else 0
        normal_stress = 3 * bulk * normal_strain
        doc = document(control, targets, **({"stress_components": ["12", "33"]} if mixed else {}))
        if mixed:
            for step in doc["steps"]:
                step["value"][:3] = [normal_strain, normal_strain, normal_stress]
        result = run(doc)
        assert len(result["steps"]) == len(expected), result
        for time, (row, answer) in enumerate(zip(result["steps"], expected), 1):
            total, stress, plastic, accumulated, yielding = answer
            assert row["time"] == row["requested_time"] == time, row
            assert row["converged"] and row["cutbacks"] == 0, row
            if control in ("stress", "mixed"):
                assert row["iterations"] > 0, row
            else:
                assert row["iterations"] == 0, row
            for key, value, normal in [("strain", total, normal_strain), ("stress", stress, normal_stress)]:
                assert len(row[key]) == 6, row
                for actual, target in zip(row[key], [normal, normal, normal, value, 0, 0]):
                    close(actual, target)
            state = row["state"]
            assert len(state["plastic_strain"]) == 6, state
            for actual, target in zip(state["plastic_strain"], shear(plastic)):
                close(actual, target)
            close(state["equivalent_plastic_strain"], accumulated)
            close(state["hardening_stress"], hardening * accumulated)
            close(row["yield"], root3 * abs(stress) - yield_stress - hardening * accumulated)
            assert (row["return_map_iterations"] > 0) == yielding, row
            assert row["dissipation"] is None, row
            assert len(row["tangent"]) == 6 and all(len(line) == 6 for line in row["tangent"]), row
            tangent = 2 * shear_modulus
            if yielding:
                tangent *= hardening / (3 * shear_modulus + hardening)
            close(row["tangent"][3][3], tangent)

        prefix = run(dict(doc, steps=doc["steps"][:2]))
        replay = run(dict(doc, steps=doc["steps"][2:], checkpoint=prefix["checkpoint"]))
        assert replay["steps"] == result["steps"][2:], replay
        assert replay["checkpoint"] == result["checkpoint"], replay

    selected = run(dict(document("strain", strain[:1]), outputs=["tangent"]))["steps"][0]
    assert "tangent" in selected and not (set(outputs) - {"tangent"}) & selected.keys(), selected
    stalled = document("stress", [0, 4])
    stalled["point"]["max_iter"] = 0
    prefix = run(dict(stalled, steps=stalled["steps"][:1]))
    failed = run(stalled, 1)
    defaults = {"strain": [], "solver": ["max_iter", "tolerance"],
                "hardening": [], "j2": ["strain_property"]}
    assert prefix["defaulted_parameters"] == failed["defaulted_parameters"] == defaults, (prefix, failed)
    assert failed["steps"] == prefix["steps"] and failed["failed_time"] == 2, failed
    assert failed["checkpoint"] == prefix["checkpoint"], failed
    # First half (4) converges elastically. The second crosses yield and
    # requires more than one correction. Roll back the provisional half too.
    for split in [document("stress", [0, 8]), document("mixed", [0, 8], stress_components=["12"])]:
        split["point"]["max_iter"] = 1
        split["max_cutbacks"] = 1
        prefix = run(dict(split, steps=split["steps"][:1]))
        failed = run(split, 1)
        assert failed["steps"] == prefix["steps"] and failed["checkpoint"] == prefix["checkpoint"]
        attempt = failed["failed_attempt"]
        assert attempt["time"] == 2 and attempt["cutbacks"] == 1 and not attempt["converged"]
        assert attempt["iterations"] == 1

    # A converged return with zero multiplier still evaluated the residual.
    near = document("strain", [(yield_stress + 0.01) / (root3 * 2 * shear_modulus)])
    near["model"]["materials"][1]["tolerance"] = 0.1
    row = run(near)["steps"][0]
    assert row["return_map_iterations"] == 1 and row["state"]["equivalent_plastic_strain"] == 0
    del near["model"]["materials"][1]["tolerance"]
    combined = document("stress", [0, 0])
    combined["model"]["materials"][2]["K"] = 1000
    combined["model"]["materials"][3].update(K=166666.67, G=76923.08, sigma_0=250)
    combined["max_cutbacks"] = 8
    combined["steps"][0]["value"] = [400, 0, 0, 40, 0, 0]
    combined["steps"][1]["value"] = [400, 0, 0, -10, 0, 0]
    last = run(combined)["steps"][-1]
    for actual, expected_component in zip(last["stress"], combined["steps"][1]["value"]):
        close(actual, expected_component)
    return document("strain", strain)


def check_damage(run):
    bulk, shear_modulus, kappa_0, beta, cap = 5000, 2000, 0.002, 300, 0.6
    point = {"strain_source": "strain", "stress_source": "damaged",
             "stress_property": "damaged_stress", "tangent_property": "damaged_tangent"}
    model = [
        {"type": "external_strain_source", "name": "strain"},
        {"type": "von_mises_state_function", "name": "state", "strain_source": "strain"},
        {"type": "strain_threshold_yield", "name": "yield", "state_source": "state", "kappa_critical": kappa_0},
        {"type": "exponential_damage_law", "name": "law", "yield_source": "yield",
         "kappa_0": kappa_0, "beta": beta, "d_max": cap},
        {"type": "linear_elasticity", "name": "elastic", "strain_producer_name": "strain",
         "K": bulk, "G": shear_modulus},
        {"type": "isotropic_damage", "name": "damaged", "elastic_source": "elastic",
         "damage_source": "law", "state_source": "state", "yield_source": "yield"},
    ]
    loads = [0.001, 0.0022, 0.0012, 0.002, 0.0028, 0.01, 0.02, -0.015]
    doc = history("strain", model, point, [(i, shear(load)) for i, load in enumerate(loads, 1)])
    result = run(doc)
    kappa, damage = kappa_0, 0
    previous_damage = 0
    for row, load in zip(result["steps"], loads):
        state = row["state"]
        equivalent = 2 * abs(load) / math.sqrt(3)
        kappa = max(kappa, equivalent)
        updated_damage = min(cap, 1 - kappa_0 / kappa * math.exp(beta * (kappa_0 - kappa)))
        undamaged_energy = 2 * shear_modulus * load**2
        close(state["equivalent_strain"], equivalent)
        close(state["kappa"], kappa)
        close(state["damage"], updated_damage)
        assert previous_damage <= state["damage"] <= cap
        previous_damage = state["damage"]
        assert row["active"] == (updated_damage > damage)
        close(row["stress"][3], (1 - updated_damage) * 2 * shear_modulus * load)
        close(row["energy"], (1 - updated_damage) * undamaged_energy)
        close(row["dissipation"], (updated_damage - damage) * undamaged_energy)
        if not row["active"]:
            close(row["tangent"][3][3], (1 - updated_damage) * 2 * shear_modulus)
        damage = updated_damage
    assert [row["active"] for row in result["steps"]] == [False, True, False, False, True, True, False, False]

    prefix = run(dict(doc, steps=doc["steps"][:2]))
    replay = run(dict(doc, steps=doc["steps"][2:], checkpoint=prefix["checkpoint"]))
    assert replay["steps"] == result["steps"][2:] and replay["checkpoint"] == result["checkpoint"]
    names = {m["name"]: f'domain::{m["name"]}' for m in model}

    def qualified(spec):
        return {key: names.get(value, value) if isinstance(value, str) else value for key, value in spec.items()}

    named = run(dict(doc, model={"materials": [qualified(m) for m in model]}, point=qualified(point)))
    assert named["steps"] == result["steps"]

    seed = {"yield::kappa": prefix["checkpoint"]["history"]["yield::kappa"]}
    seeded = run(dict(doc, initial_history=seed, steps=doc["steps"][2:3]))["steps"][0]
    assert seeded == result["steps"][2] and seeded["dissipation"] == 0
    selected = run(dict(doc, outputs=[], steps=doc["steps"][:1]))["steps"][0]
    assert {"active", "energy"} <= selected.keys()
    assert not {"state", "dissipation", "tangent"} & selected.keys()

    # Differentiate all stress components against the six tensor-strain controls
    # from the same committed state, on the active, unloading and capped branches.
    for load in [0.003, 0.001, 0.01]:
        value = [0.0002, -0.0001, 0, load, 0.0003, 0.0001]

        def replay_at(value):
            return run(dict(doc, checkpoint=prefix["checkpoint"], steps=[{"time": 3, "value": value}]))["steps"][0]

        tangent = replay_at(value)["tangent"]
        h = 1e-8
        for column in range(6):
            plus, minus = value.copy(), value.copy()
            plus[column] += h
            minus[column] -= h
            for i, (p, m) in enumerate(zip(replay_at(plus)["stress"], replay_at(minus)["stress"])):
                assert math.isclose(tangent[i][column], (p - m) / (2 * h), rel_tol=1e-7, abs_tol=1e-6)

    # The unscaled deviator squared underflows, but the damage branch and its
    # derivative remain representable at this threshold and modulus.
    tiny_parameters = {
        "yield": {"kappa_critical": 1e-170},
        "law": {"kappa_0": 1e-170, "beta": 1e170, "d_max": 0.95},
        "elastic": {"K": 5e150, "G": 2e150},
    }
    tiny_model = [dict(m, **tiny_parameters.get(m["name"], {})) for m in model]

    def tiny_at(load):
        return run(history("strain", tiny_model, point, [(1, shear(load))]))["steps"][0]

    load, h = 2e-170, 1e-176
    tiny = tiny_at(load)
    assert tiny["active"] and 0 < tiny["state"]["damage"] < 0.95, tiny
    assert math.isclose(tiny["state"]["equivalent_strain"], 2 * load / math.sqrt(3), rel_tol=1e-12)
    difference = (tiny_at(load + h)["stress"][3] - tiny_at(load - h)["stress"][3]) / (2 * h)
    assert math.isclose(tiny["tangent"][3][3], difference, rel_tol=1e-7)

    # The unweighted sum 1/kappa + beta overflows even though the tangent is finite.
    tiny_parameters = {
        "yield": {"kappa_critical": 5e-309},
        "law": {"kappa_0": 5e-309, "beta": 1e308, "d_max": 0.95},
        "elastic": {"K": 5000, "G": 2000},
    }
    tiny_model = [dict(m, **tiny_parameters.get(m["name"], {})) for m in model]
    tiny = tiny_at(math.sqrt(3) * 5e-309)
    retained = 0.5 * math.exp(-0.5)
    assert math.isclose(tiny["state"]["damage"], 1 - retained)
    assert math.isclose(tiny["tangent"][3][3], -4000 * retained)

    # A converged provisional half-step rolls back when the full target fails.
    stall_model = [dict(m, d_max=0.95) if m["name"] == "law" else m for m in model]
    start = shear(0.0027)
    target = [0, 0, 4, -0.005, 0, 0]
    mixed = history("mixed", stall_model, dict(point, max_iter=1), [(1, start), (2, target)],
                    stress_components=["33"], max_cutbacks=1)
    accepted = run(dict(mixed, steps=mixed["steps"][:1]))
    midpoint = [(a + b) / 2 for a, b in zip(start, target)]
    provisional = run(dict(mixed, steps=[{"time": 1.5, "value": midpoint}], checkpoint=accepted["checkpoint"]))
    assert provisional["steps"][0]["iterations"] == 1
    failed = run(mixed, 1)
    assert failed["steps"] == accepted["steps"] and failed["checkpoint"] == accepted["checkpoint"]
    assert failed["failed_attempt"]["time"] == 2 and failed["failed_attempt"]["cutbacks"] == 1

    for graph, error in [
        ([dict(m, d_max=1) if m["name"] == "law" else m for m in model], "d_max"),
        ([dict(m, kappa_critical=0.001) if m["name"] == "yield" else m for m in model], "kappa_critical"),
        ([dict(m, K=0) if m["name"] == "elastic" else m for m in model], "positive K and G"),
        ([dict(m, strain_source="other") if m["name"] == "state" else m for m in model]
         + [{"type": "external_strain_source", "name": "other"}], "common strain"),
        ([dict(m, tangent_source="other") if m["name"] == "damaged" else m for m in model]
         + [dict(model[4], name="other")], "elastic tangent chain"),
    ]:
        assert error in run(dict(doc, model={"materials": graph}), 2)["error"]
    assert "stress and tangent outputs" in run(dict(doc, point=dict(point, stress_property="stress")), 2)["error"]
    assert "kappa >= kappa_0" in run(dict(doc, initial_history={"yield::kappa": 0}), 2)["error"]


def check_scalar(run, plugin):
    def document(kind, values, **options):
        return history(
            "scalar_strain",
            [{"type": "external_scalar_source", "name": name} for name in ("strain", "time")]
            + [{"type": f"history_{kind}", "name": "law"}],
            {"strain_source": "strain", "time_source": "time", "stress_source": "law",
             "state": {"q": "law::q"}},
            [(time, [value]) for time, value in values],
            units="Pa", outputs=["state", "tangent"], plugins=[plugin], **options,
        )

    values = [(0.5, 0.5), (1.5, 1.25), (2, -0.25), (3, 0)]
    doc = document("relaxation", values)
    baseline = run(doc)
    seeded_doc = dict(doc, initial_history={"law::q": 0.1})
    seeded = run(seeded_doc)
    for result, initial in [(baseline, 0.125), (seeded, 0.1)]:
        previous_time, q = 0, initial
        assert len(result["steps"]) == len(values), result
        for row, (time, strain) in zip(result["steps"], values):
            dt = time - previous_time
            q = (q + dt / 2 * strain) / (1 + dt / 2)
            assert row["time"] == row["requested_time"] == time
            assert row["strain"] == [strain] and row["converged"] and row["cutbacks"] == 0, row
            close(row["state"]["q"], q)
            close(row["stress"][0], 10 * (strain - q))
            close(row["tangent"][0][0], 10 / (1 + dt / 2))
            previous_time = time

    prefix = run(dict(seeded_doc, steps=doc["steps"][:2]))
    replay = run(dict(doc, steps=doc["steps"][2:], checkpoint=prefix["checkpoint"]))
    assert replay["steps"] == seeded["steps"][2:], replay
    assert replay["checkpoint"] == seeded["checkpoint"], replay
    assert run(doc) == baseline
    run(dict(seeded_doc, checkpoint=prefix["checkpoint"], steps=doc["steps"][2:]), 2)
    run(dict(doc, initial_history={"law::absent": 0.1}), 2)
    run(dict(doc, initial_history={"strain::state": 1.0}), 2)
    incomplete = dict(prefix["checkpoint"], history={"law::q": 0.1})
    run(dict(doc, checkpoint=incomplete, steps=doc["steps"][2:]), 2)

    # Generated without a partial. Unrequested tangents must not be registered.
    diagnostics = document("diagnostics", [(1, 0.5)])
    diagnostics["point"].update({"yield": "law::yield_function", "dissipation": "law::dissipation"})
    diagnostics["outputs"] = ["yield", "dissipation"]
    row = run(diagnostics)["steps"][0]
    close(row["yield"], -0.75)
    close(row["dissipation"], 0.0625)
    assert "tangent" not in row
    diagnostics["point"]["tangent"] = False
    diagnostics["outputs"].append("tangent")
    assert run(diagnostics)["steps"][0]["tangent"] is None

    requested = [(0.5, 0.25), (1.5, 1.25)]
    retry = document("retry", requested)
    run(dict(document("retry", [(2, 0.25)]), checkpoint=prefix["checkpoint"]), 2)
    accepted = run(dict(retry, steps=retry["steps"][:1]))
    failed = run(retry, 1)
    assert failed["steps"] == accepted["steps"] and failed["error"], failed
    assert failed["checkpoint"] == accepted["checkpoint"] and failed["failed_time"] == 1.5, failed

    refined = run(dict(retry, max_cutbacks=1))
    rows = refined["steps"]
    assert rows[0] == accepted["steps"][0]
    assert [(row["requested_time"], row["time"]) for row in rows] == [(0.5, 0.5), (1.5, 1), (1.5, 1.5)]
    assert [row["strain"] for row in rows] == [[0.25], [0.75], [1.25]]
    assert any(row["cutbacks"] > 0 for row in rows[1:])
    for row, q in zip(rows, [0.25, 1.25, 3.75]):
        close(row["state"]["q"], q)
        close(row["stress"][0], q)
        close(row["tangent"][0][0], 1)
    from_failure = run(dict(retry, steps=retry["steps"][1:], max_cutbacks=1,
                            checkpoint=failed["checkpoint"]))
    assert from_failure["steps"] == rows[1:]
    assert from_failure["checkpoint"] == refined["checkpoint"]


def check_finite_strain(run, plugin):
    identity = [1, 1, 1, 0, 0, 0, 0, 0, 0]
    mu, lam, gamma = 4, 7.5, 0.35
    shear = [1, 1, 1, 0, 0, 0, gamma, 0, 0]

    def document(control, targets, **options):
        return history(
            control,
            [{"type": "external_deformation_gradient_source", "name": "F"},
             {"type": "matlaw_NeoHooke", "name": "law", "deformation_gradient_source": "F",
              "p_mu": mu, "p_lambda": lam}],
            {"deformation_gradient_source": "F", "stress_source": "law"},
            list(enumerate(targets, 1)),
            plugins=[plugin], **options,
        )

    stretch = 1.2
    prescribed = document("deformation", [identity, shear, [stretch, *identity[1:]]])
    baseline = run(prescribed)
    reference, row, dilated = baseline["steps"]
    assert reference["stress"] == [0] * 9 and reference["energy"] == 0, reference
    assert row["strain"] == shear and row["iterations"] == 0, row
    assert row["state"] is row["yield"] is row["dissipation"] is row["return_map_iterations"] is None
    close(row["energy"], mu * gamma**2 / 2)
    for key, normal in [("stress", 0), ("second_piola", -mu * gamma**2), ("cauchy", mu * gamma**2)]:
        assert len(row[key]) == 9, row
        expected = [0, normal, 0, mu * gamma, 0, 0, mu * gamma, 0, 0]
        for actual, component in zip(row[key], expected):
            close(actual, component)

    # Uniaxial stretch changes volume. The Piola pullback and the Cauchy
    # push-forward have different stretch factors in the axial and lateral slots.
    log_j = math.log(stretch)
    axial = mu * (stretch - 1 / stretch) + lam * log_j / stretch
    lateral = lam * log_j
    for key, primary, transverse in [
        ("stress", axial, lateral),
        ("second_piola", axial / stretch, lateral),
        ("cauchy", axial, lateral / stretch),
    ]:
        for actual, component in zip(dilated[key], [primary, transverse, transverse, 0, 0, 0, 0, 0, 0]):
            close(actual, component)
    close(dilated["energy"], mu * (stretch**2 - 1) / 2 - mu * log_j + lam * log_j**2 / 2)

    # Perturb F12 and F21 independently, as well as the other seven components.
    h = 1e-6
    perturbed = []
    for j in range(9):
        for delta in [h, -h]:
            F = shear.copy()
            F[j] += delta
            perturbed.append(F)
    samples = run(document("deformation", perturbed, outputs=[]))["steps"]
    assert all("tangent" not in sample for sample in samples)
    assert len(row["tangent"]) == 9 and all(len(line) == 9 for line in row["tangent"]), row
    for j, (plus, minus) in enumerate(zip(samples[::2], samples[1::2])):
        for i in range(9):
            close(row["tangent"][i][j], (plus["stress"][i] - minus["stress"][i]) / (2 * h))

    # P21 control recovers the lower shear, with F12 prescribed at zero.
    mixed = document("mixed_deformation", [[1, 1, 1, 0, 0, 0, mu * gamma, 0, 0],
                                          [1, 1, 1, 0, 0, 0, -mu * gamma, 0, 0]],
                     stress_components=["21"])
    result = run(mixed)
    first, last = result["steps"]
    assert first["iterations"] > 0 and last["iterations"] > 0
    close(first["strain"][6], gamma)
    close(last["strain"][6], -gamma)
    assert first["strain"][3] == last["strain"][3] == 0
    prefix = run(dict(mixed, steps=mixed["steps"][:1]))
    checkpoint = prefix["checkpoint"]
    assert checkpoint["value"] == mixed["steps"][0]["value"]
    assert checkpoint["history"]["F::deformation_gradient"] == first["strain"]
    resume = dict(mixed, steps=mixed["steps"][1:], checkpoint=checkpoint)
    replay = run(resume)
    assert replay["steps"] == [last] and replay["checkpoint"] == result["checkpoint"]
    invalid_history = dict(checkpoint, history={"F::deformation_gradient": [0] * 9})
    assert "det F" in run(dict(resume, checkpoint=invalid_history), 2)["error"]

    # The first full Newton correction crosses det F = 0. The half-step starts at
    # the reference deformation and finds a valid compressive state.
    compression = document("mixed_deformation", [[-20, 1, 1, 0, 0, 0, 0, 0, 0]], stress_components=["11"])
    failed = run(compression, 1)
    assert "det F" in failed["error"] and failed["steps"] == []
    assert failed["checkpoint"]["value"] == [0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert failed["checkpoint"]["history"]["F::deformation_gradient"] == identity
    refined = run(dict(compression, max_cutbacks=1))
    assert len(refined["steps"]) == 2, refined
    for part, time in zip(refined["steps"], [0.5, 1]):
        assert part["cutbacks"] == 1 and part["requested_time"] == 1 and part["time"] == time
        assert 0 < part["strain"][0] < 1 and part["strain"][1:3] == [1, 1]
        close(part["stress"][0], -20 * time)

    # Prescribing an inverted endpoint fails after a valid provisional half-step.
    inverted = document("deformation", [identity, [-0.5, *identity[1:]]], max_cutbacks=1)
    failed = run(inverted, 1)
    assert "det F" in failed["error"] and failed["steps"] == [reference]
    assert failed["failed_attempt"]["time"] == 2 and failed["failed_attempt"]["cutbacks"] == 1
    assert failed["checkpoint"]["history"]["F::deformation_gradient"] == identity

    overflow = document("deformation", [identity, [1, 1, 1, 1e200, 0, 0, 0, 0, 0]], max_cutbacks=1)
    failed = run(overflow, 1)
    assert "non-finite" in failed["error"] and failed["steps"] == [reference], failed
    assert failed["failed_attempt"]["cutbacks"] == 1
    assert failed["checkpoint"]["history"]["F::deformation_gradient"] == identity

    for names in [[], ["21", "21"], ["31", "99"], [21], ["11", "22", "33", "12", "13", "23", "21", "31", "32"]]:
        invalid = run(dict(mixed, stress_components=names), 2)
        assert "stress_components" in invalid["error"], invalid
    run(dict(prescribed, stress_components=["21"]), 2)
    run(dict(prescribed, steps=[{"time": 1, "value": identity[:6]}]), 2)
    run(dict(prescribed, steps=[{"time": 1, "value": [*identity[:8], "0"]}]), 2)
    seed = run(dict(prescribed, initial_history={"F::deformation_gradient": [1, 1, 1, 0, 0, 0]}), 2)
    assert "cannot override load sources" in seed["error"], seed
    unconnected = document("deformation", [shear])
    unconnected["model"]["materials"].append({"type": "external_deformation_gradient_source", "name": "other_F"})
    unconnected["point"]["deformation_gradient_source"] = "other_F"
    assert "must drive the stress output" in run(unconnected, 2)["error"]
    unconnected["point"].update(deformation_gradient_source="F", tangent_source="other_law")
    unconnected["model"]["materials"].append(
        dict(unconnected["model"]["materials"][1], name="other_law", deformation_gradient_source="other_F")
    )
    assert "requires the stress material's" in run(unconnected, 2)["error"]
    for key, prop in [("stress_property", "other_stress"), ("tangent_property", "other_tangent")]:
        invalid = dict(prescribed, point=dict(prescribed["point"], **{key: prop}))
        assert "requires the stress material's" in run(invalid, 2)["error"]


def check_invalid(run, valid):
    for changes in [
        {"schema_version": 2},
        {"control": "mixed"},
        {"stress_components": ["22"]},
        {"units": {"time": "s", "strain": "1"}},
        {"steps": [{"time": 0, "value": shear(0)}]},
        {"steps": [{"time": 1, "value": shear(0)}, {"time": 1, "value": shear(1)}]},
        {"steps": [{"time": 1, "value": [1]}]},
        {"steps": [{"time": 1, "value": shear("0.001")}]},
        {"max_cutbacks": -1},
        {"outputs": ["unknown"]},
        {"unknown": True},
    ]:
        invalid = run(dict(valid, **changes), 2)
        assert invalid["error"], invalid
    for components in [[], ["22", "22"], ["21"], [22], "22", None, ["11", "22", "33", "12", "13", "23"]]:
        invalid = run(dict(valid, control="mixed", stress_components=components), 2)
        assert "stress_components" in invalid["error"], invalid
    run('{"schema_version":', 2)
    run(json.dumps(valid).replace('"time": 1', '"time": 1e999', 1), 2)

    materials = valid["model"]["materials"]
    incomplete = dict(materials[-1])
    del incomplete["K"]
    invalid = run(dict(valid, model={"materials": materials[:-1] + [incomplete]}), 2)
    assert "missing" in invalid["error"] and "'K'" in invalid["error"] and "j2" in invalid["error"], invalid

    logger = {"type": "property_console_logger", "name": "log", "input": {"j2": ["equivalent_plastic_strain"]}}
    invalid = run(dict(valid, model={"materials": materials + [logger]}), 2)
    assert "property_console_logger" in invalid["error"] and "stdout" in invalid["error"], invalid


def check_legacy(tool, out):
    source = Path(__file__).with_name("cli") / "elastic.json"
    process = subprocess.run([tool, str(source), str(out)], capture_output=True, text=True)
    assert process.returncode == 0 and not process.stdout, process
    assert process.stderr.splitlines() == [
        'info material.defaulted_parameters defaults={"elastic":["strain_property"]}'
    ], process.stderr
    resolved = json.loads((out / "resolved.json").read_text(encoding="utf-8"))
    assert resolved["defaulted_parameters"] == {"strain": [], "elastic": ["strain_property"]}, resolved

    with (out / "u.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        components = ["11", "22", "33", "12", "13", "23"]
        assert reader.fieldnames == ["step", "time", "load", "iterations", "converged", "tangent_error"] + [
            f"{name}_{component}" for name in ("strain", "stress") for component in components
        ], reader.fieldnames
        rows = list(reader)
    assert [row["step"] for row in rows] == ["0", "1", "2"], rows
    assert all(row["converged"] == "1" for row in rows), rows
    close(float(rows[-1]["strain_11"]), 0.001)
    with (out / "u_iterations.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["step", "iteration", "residual"], reader.fieldnames
        assert list(reader)


def main(tool, plugin):
    with tempfile.TemporaryDirectory(prefix="history-cli-") as directory:
        source = Path(directory) / "history.json"

        def run(document, code=0):
            source.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")
            process = subprocess.run([tool, "--history", str(source)], capture_output=True, text=True)
            assert process.returncode == code, (document, process.returncode, process.stdout, process.stderr)
            assert not process.stderr, process.stderr
            result = json.loads(process.stdout)
            assert result["schema_version"] == 1 and result["status"] == STATUSES[code], result
            return result

        check_elastic(run)
        valid = check_j2(run)
        check_damage(run)
        check_scalar(run, str(Path(plugin).resolve()))
        check_finite_strain(run, str(Path(plugin).resolve()))
        check_invalid(run, valid)
        check_legacy(tool, Path(directory) / "legacy")


if __name__ == "__main__":
    main(*sys.argv[1:])
