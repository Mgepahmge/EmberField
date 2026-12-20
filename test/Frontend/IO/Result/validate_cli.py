import argparse
import csv
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET


def run(command, cwd, expected=0):
    result = subprocess.run([str(x) for x in command], cwd=cwd, capture_output=True, text=True)
    assert (result.returncode == expected if expected is not None else result.returncode != 0), (
        result.returncode, result.stdout, result.stderr
    )
    return result


def check_directory(directory, transient, vtk_enabled):
    summary = json.loads((directory / "run-summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == summary["solveStatus"] == summary["outputStatus"] == "completed"
    assert summary["lastAcceptedStep"] == summary["lastPersistedStep"]
    assert Path(summary["input"]["effectiveCase"]["output"]["directory"]) == directory
    for table in summary["tables"].values():
        if table is None:
            continue
        data = (directory / table["path"]).read_bytes()
        assert len(data) == int(table["committedBytes"])
        assert len(list(csv.reader(data.decode("utf-8").splitlines()))) == int(table["committedRows"]) + 1
    frames = summary["frames"]
    assert len({f["path"] for f in frames}) == len(frames)
    for frame in frames:
        path = directory / frame["path"]
        assert path.stat().st_size == int(frame["bytes"])
        if vtk_enabled:
            import vtk
            reader = vtk.vtkXMLUnstructuredGridReader()
            errors = []
            reader.AddObserver("ErrorEvent", lambda *_: errors.append(True))
            reader.SetFileName(str(path))
            reader.Update()
            grid = reader.GetOutput()
            assert not errors and grid.GetNumberOfPoints() == int(summary["mesh"]["pointCount"])
            assert grid.GetNumberOfCells() == int(summary["mesh"]["cellCount"])
            point = grid.GetPointData()
            assert point.GetArray("temperature").GetNumberOfTuples() == grid.GetNumberOfPoints()
            assert point.GetArray("sourceNodeTag").GetDataTypeAsString() == "unsigned long long"
            for definition in summary["fieldDefinitions"]:
                data = point if definition["association"] == "point" else grid.GetCellData()
                array = data.GetArray(definition["name"])
                assert array and array.GetNumberOfComponents() == definition["components"]
                assert all(math.isfinite(x) for i in range(array.GetNumberOfTuples()) for x in array.GetTuple(i))
            assert grid.GetFieldData().GetArray("stepIndex").GetValue(0) == int(frame["step"])
            if transient:
                assert grid.GetFieldData().GetArray("TimeValue").GetValue(0) == frame["timeS"]
    pvd = directory / "temperature.pvd"
    assert pvd.exists() == (transient and bool(frames))
    if pvd.exists():
        entries = ET.parse(pvd).findall("./Collection/DataSet")
        assert [(e.attrib["file"], float(e.attrib["timestep"])) for e in entries] == [
            (f["path"], f["timeS"]) for f in frames
        ]
    return summary


def check_continuous_boundaries(binary, cases, root, vtk_enabled):
    base = json.loads((cases / "continuous-heating.json").read_text(encoding="utf-8"))
    base["mesh"]["path"] = str((cases / "plate.msh").resolve())
    base["sources"] = []
    variations = [
        ("temperature", "temperature", "300 + 20*sin(pi*t/2)"),
        ("outwardFlux", "flux", "-200000*(1 + t^2)"),
        ("convection", "coefficient", "100000*(1 + t^2)"),
        ("convection", "ambientTemperature", "300 + 20*sin(pi*t/2)"),
    ]

    # Unit square split along the bottom-left to top-right diagonal.
    # Assembled P1 mass is C_v*thickness/24 times this stencil. Stiffness
    # is k*thickness/2 times the four-edge cycle Laplacian.
    node_tags = (5000000001, 8, 42, 7)
    mass = ((4, 1, 2, 1), (1, 2, 1, 0), (2, 1, 4, 1), (1, 0, 1, 2))
    mass_scale = 3900000 * .01 / 24
    stiffness_scale = 15 * .01 / 2
    for kind, parameter, formula in variations:
        definition = copy.deepcopy(base)
        boundary = {
            "id": "right", "kind": kind,
            "region": {"kind": "physicalGroup", "dimension": 1, "tag": 22},
        }
        if kind == "convection":
            boundary["coefficient"] = {"argument": "t", "default": "100000"}
            boundary["ambientTemperature"] = {"argument": "t", "default": "285"}
        boundary[parameter] = {"argument": "t", "default": formula}
        definition["boundaries"] = [boundary]
        name = f"continuous-{parameter}"
        case = root / f"{name}.json"
        case.write_text(json.dumps(definition), encoding="utf-8")
        run([binary, case, "--output-root", root / "results", "--output", name], root)
        directory = root / "results" / name
        summary = check_directory(directory, True, vtk_enabled)
        info = summary["input"]["timeEvaluation"]
        assert info["eventCount"] == "0" and info["plannedStepCount"] == "4", parameter
        effective = summary["input"]["effectiveCase"]["boundaries"][0][parameter]
        assert effective == boundary[parameter], parameter
        assert [frame["timeS"] for frame in summary["frames"]] == [0., .25, .5, .75, 1.], parameter

        previous = [300.] * 4
        max_residual = 0.
        max_prescribed_error = 0.
        for frame in summary["frames"]:
            t = frame["timeS"]
            tree = ET.parse(directory / frame["path"])
            point_data = tree.find("./UnstructuredGrid/Piece/PointData")
            tags = map(int, point_data.find("DataArray[@Name='sourceNodeTag']").text.split())
            values = map(float, point_data.find("DataArray[@Name='temperature']").text.split())
            by_tag = dict(zip(tags, values, strict=True))
            assert set(by_tag) == set(node_tags), parameter
            temperature = [by_tag[tag] for tag in node_tags]
            if t == 0:
                assert temperature == previous, parameter
                continue

            rate = [(value - old) / .25 for value, old in zip(temperature, previous, strict=True)]
            residual = [
                mass_scale * sum(weight * value for weight, value in zip(row, rate, strict=True))
                + stiffness_scale * ((temperature[i] - temperature[i - 1])
                                     + (temperature[i] - temperature[(i + 1) % 4]))
                for i, row in enumerate(mass)
            ]
            ramp = 300 + 20 * math.sin(math.pi * t / 2)
            if kind == "temperature":
                max_prescribed_error = max(max_prescribed_error, *(abs(temperature[i] - ramp) for i in (1, 2)))
                free_residual = [residual[i] for i in (0, 3)]
            elif kind == "outwardFlux":
                flux = -200000 * (1 + t*t)
                for i in (1, 2):
                    residual[i] += .01 * flux / 2
                free_residual = residual
            else:
                h = 100000 * (1 + t*t) if parameter == "coefficient" else 100000
                ambient = ramp if parameter == "ambientTemperature" else 285
                for i, j in ((1, 2), (2, 1)):
                    residual[i] += h * .01 / 6 * (2 * (temperature[i] - ambient) + temperature[j] - ambient)
                free_residual = residual
            max_residual = max(max_residual, *(abs(value) for value in free_residual))
            previous = temperature

        # The solver's relative tolerance is scaled by the full Kelvin history RHS.
        assert max_residual < 2e-5, (parameter, max_residual)
        assert max_prescribed_error < 1e-10, (parameter, max_prescribed_error)
        print(f"{parameter}: max nodal balance residual {max_residual:.3g} W, "
              f"max prescribed error {max_prescribed_error:.3g} K")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--vtk", action="store_true")
    args = parser.parse_args()
    source = json.loads((args.cases / "steady.json").read_text(encoding="utf-8"))
    source["mesh"]["path"] = str((args.cases / "plate.msh").resolve())
    source["output"] = {"fields": ["temperature", "temperatureGradient", "heatFlux"], "encoding": "ascii"}
    with tempfile.TemporaryDirectory(prefix="emberfield-cli-") as folder:
        root = Path(folder)
        binary = root / "bin" / args.executable.name
        binary.parent.mkdir()
        shutil.copy2(args.executable, binary)
        help_text = run([binary, "--help"], root).stdout
        assert "--resource-limits" in help_text and "--max-values" not in help_text
        assert "GPU-Accelerated Thermal FEM Solver" not in help_text
        version_text = run([binary, "--version"], root).stdout
        assert "EmberField 0.1.0" in version_text and "GPU" not in version_text
        run([binary], root, expected=None)
        case = root / "plate.multi.json"
        case.write_text(json.dumps(source), encoding="utf-8")
        steady_run = run([binary, case], root)
        assert "GPU-Accelerated Thermal FEM Solver" in steady_run.stdout
        assert "GPU" in steady_run.stdout and "CUDA" in steady_run.stdout
        assert "[准备]" in steady_run.stdout and "[算例]" in steady_run.stdout
        assert "[进度]" in steady_run.stdout and "[完成]" in steady_run.stdout
        default = check_directory(binary.parent / "plate.multi", False, args.vtk)
        assert default["frames"][0]["timeS"] is None
        limits = root / "resource-limits.json"
        invalid_limits = [
            '{}', '[]', '{"schemaVersion":2}', '{"schemaVersion":true}',
            '{"schemaVersion":1,"unknown":{}}',
            '{"schemaVersion":1,"case":{"maxValues":2,"maxValues":3}}',
            '{"schemaVersion":1,"schemaVersion":1}',
            '{"schemaVersion":1} trailing',
            '{"schemaVersion":1,"case":{"maxValues":9223372036854775808}}',
        ]
        for group, field in [("case", "maxValues"), ("mesh", "maxBytes"),
                             ("space", "maxCells"), ("preparation", "maxCells"),
                             ("assembly", "maxNonzeros"), ("integration", "maxScalars"),
                             ("output", "maxOutputBytes")]:
            invalid_limits += [json.dumps({"schemaVersion": 1, group: value})
                               for value in [None, [], 1, {"typo": 1}]]
            invalid_limits += [json.dumps({"schemaVersion": 1, group: {field: value}})
                               for value in [0, -1, 1.5, 1.0, True, "100", None]]
        for index, text in enumerate(invalid_limits):
            limits.write_text(text, encoding="utf-8")
            directory = root / "results" / f"invalid-{index}"
            failure = run([binary, case, "--resource-limits", limits,
                           "--output-root", directory.parent, "--output", directory.name], root, expected=1)
            assert str(limits) in failure.stderr and not directory.exists()
        run([binary, case, "--resource-limits", root / "missing.json"], root, expected=None)
        # Every stage must actually consume its caller-supplied budget.
        for group, field, code in [("case", "maxValues", 2), ("mesh", "maxBytes", 1),
                                   ("space", "maxGlobalDofs", 2), ("preparation", "maxDofs", 2),
                                   ("assembly", "maxDofs", 1), ("integration", "maxScalars", 1),
                                   ("output", "maxDeviceBytes", 1)]:
            limits.write_text(json.dumps({"schemaVersion": 1, group: {field: 1}}), encoding="utf-8")
            run([binary, case, "--resource-limits", limits, "--output-root", root / "results",
                 "--output", f"limited-{group}"], root, expected=code)
        # Overrides are merged before validation; unspecified output values remain unchanged.
        source["output"]["limits"] = {"maxMonitors": 1, "maxFrames": 17}
        source["output"]["monitors"] = [
            {"id": "a", "kind": "node", "nodeTag": "5000000001"},
            {"id": "b", "kind": "node", "nodeTag": "8"},
        ]
        case.write_text(json.dumps(source), encoding="utf-8")
        limits.write_text(json.dumps({"schemaVersion": 1, "case": {"maxValues": 5000000},
                                      "output": {"maxMonitors": 100}}), encoding="utf-8")
        run([binary, case, "--resource-limits", limits, "--output-root", root / "results",
             "--output", "explicit-budget"], root)
        explicit = check_directory(root / "results/explicit-budget", False, args.vtk)
        effective = explicit["input"]["effectiveCase"]["output"]["limits"]
        assert int(effective["maxMonitors"]) == 100 and int(effective["maxFrames"]) == 17
        del source["output"]["limits"]
        del source["output"]["monitors"]
        case.write_text(json.dumps(source), encoding="utf-8")
        limits.write_text('{"schemaVersion":1}', encoding="utf-8")
        run([binary, case, "--resource-limits", limits, "--output-root", root / "results",
             "--output", "default-budget"], root)
        check_directory(root / "results/default-budget", False, args.vtk)
        run([binary, case, "--resource-limits", args.cases.resolve().parents[1] / "limits.json",
             "--output-root", root / "results", "--output", "shipped-example"], root)
        check_directory(root / "results/shipped-example", False, args.vtk)
        run([binary, case], root, expected=None)
        run([binary, case, "--output", "../escape"], root, expected=None)
        source["analysis"]["type"] = "transient"
        source["initialState"] = {"defaultTemperature": {"kind": "constant", "value": 300}}
        source["time"] = {"start": 0, "end": .25, "step": .1}
        for material in source["materials"]:
            material["volumetricHeatCapacity"] = {"argument": "T", "default": "3900000"}
        source["output"].update({"encoding": "appendedRaw", "includeInitial": False, "includeFinal": True,
                                  "schedule": {"kind": "everySteps", "interval": 2}})
        case.write_text(json.dumps(source), encoding="utf-8")
        transient_run = run([binary, case, "--output-root", root / "results", "--output", "transient"], root)
        assert "瞬态，共 3 步" in transient_run.stdout
        assert "[     0]" in transient_run.stdout and "[     3]" in transient_run.stdout
        transient = check_directory(root / "results/transient", True, args.vtk)
        assert [int(f["step"]) for f in transient["frames"]] == [2, 3]
        with (root / "results/transient/steps.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 4 and rows[0]["kind"] == "initial"
        assert math.isclose(float(rows[-1]["dt_s"]), .05) and float(rows[-1]["time_s"]) == .25
        temporal = copy.deepcopy(source)
        temporal["boundaries"] = []
        temporal["time"]["maxSteps"] = 4
        temporal["sources"][0]["value"] = {
            "argument": "t", "intervals": [[0, .15]], "expressions": ["7800000*t"],
            "default": "7800000*t"
        }
        temporal["output"].update({"encoding": "ascii", "includeInitial": True,
                                    "schedule": {"kind": "everySteps", "interval": 1}})
        time_case = root / "temporal.json"
        time_case.write_text(json.dumps(temporal), encoding="utf-8")
        run([binary, time_case, "--output-root", root / "results", "--output", "temporal"], root)
        time_directory = root / "results/temporal"
        time_summary = check_directory(time_directory, True, args.vtk)
        info = time_summary["input"]["timeEvaluation"]
        assert info["eventCount"] == "1" and info["plannedStepCount"] == "4"
        assert info["sampling"] == "backwardEulerRightEndpoint"
        assert time_summary["input"]["effectiveCase"]["sources"][0]["value"]["default"] == "7800000*t"
        expected, previous_time = 300., 0.
        for frame in time_summary["frames"]:
            t = frame["timeS"]
            expected += 2 * t * (t - previous_time)
            tree = ET.parse(time_directory / frame["path"])
            values = tree.find("./UnstructuredGrid/Piece/PointData/DataArray[@Name='temperature']")
            assert values is not None
            assert all(math.isclose(float(v), expected, abs_tol=1e-8) for v in values.text.split())
            previous_time = t
        continuous = args.cases.resolve() / "continuous-heating.json"
        run([binary, continuous, "--output-root", root / "results", "--output", "continuous"], root)
        directory = root / "results/continuous"
        summary = check_directory(directory, True, args.vtk)
        assert summary["input"]["timeEvaluation"]["eventCount"] == "0"
        expected = 300.
        previous_time = 0.
        assert [frame["timeS"] for frame in summary["frames"]] == [0., .25, .5, .75, 1.]
        for frame in summary["frames"]:
            t = frame["timeS"]
            expected += (2 + math.sin(math.pi * t)) * (t - previous_time)
            tree = ET.parse(directory / frame["path"])
            values = tree.find("./UnstructuredGrid/Piece/PointData/DataArray[@Name='temperature']")
            assert values is not None
            assert all(math.isclose(float(v), expected, rel_tol=0, abs_tol=1e-8) for v in values.text.split())
            previous_time = t
        check_continuous_boundaries(binary, args.cases.resolve(), root, args.vtk)
        temporal["time"]["maxSteps"] = 3
        time_case.write_text(json.dumps(temporal), encoding="utf-8")
        rejection = run([binary, time_case, "--output-root", root / "results", "--output", "event-budget"],
                        root, expected=2)
        assert "TIME_STEP_BUDGET" in rejection.stderr
        assert not (root / "results/event-budget").exists()
        temporal["time"]["maxSteps"] = 4
        temporal["boundaries"] = [{"id": "overflow", "region": {"kind": "physicalGroup", "dimension": 1, "tag": 22},
            "kind": "convection", "coefficient": {"argument": "t", "default": "1e308*(t/.25)"},
            "ambientTemperature": {"argument": "t", "default": "1e308"}}]
        time_case.write_text(json.dumps(temporal), encoding="utf-8")
        run([binary, time_case, "--output-root", root / "results", "--output", "time-overflow"], root, expected=1)
        overflow = json.loads((root / "results/time-overflow/run-summary.json").read_text(encoding="utf-8"))
        assert overflow["status"] == "failed" and overflow["lastAcceptedStep"] == "0"
        with (root / "results/time-overflow/steps.csv").open(newline="") as stream:
            attempts = list(csv.DictReader(stream))
        assert attempts[-1]["kind"] == "failedAttempt"
        source["output"]["includeFinal"] = False
        case.write_text(json.dumps(source), encoding="utf-8")
        run([binary, case, "--output-root", root / "results", "--output", "interval-only"], root)
        interval = check_directory(root / "results/interval-only", True, args.vtk)
        assert [int(f["step"]) for f in interval["frames"]] == [2]
        source["output"]["schedule"]["interval"] = 100
        case.write_text(json.dumps(source), encoding="utf-8")
        run([binary, case, "--output-root", root / "results", "--output", "no-fields"], root)
        no_fields = check_directory(root / "results/no-fields", True, args.vtk)
        assert not no_fields["frames"]
        source["linearSolver"] = {"method": "cg", "maxIterations": 1, "relativeTolerance": 1e-14,
                                  "absoluteTolerance": 1e-14}
        case.write_text(json.dumps(source), encoding="utf-8")
        run([binary, case, "--output-root", root / "results", "--output", "failed"], root, expected=3)
        failure = json.loads((root / "results/failed/run-summary.json").read_text(encoding="utf-8"))
        assert failure["status"] == failure["solveStatus"] == "failed"
        assert not failure["frames"] and failure["lastAcceptedStep"] == "0"
        assert failure["lastPersistedStep"] == "0"
        if os.name == "posix":
            source["linearSolver"] = {"method": "cg", "maxIterations": 1000,
                                      "relativeTolerance": 1e-8, "absoluteTolerance": 1e-10}
            source["time"] = {"start": 0, "end": 100, "step": .001}
            case.write_text(json.dumps(source), encoding="utf-8")
            directory = root / "results/interrupted"
            process = subprocess.Popen([str(binary), str(case), "--output-root", str(root / "results"),
                                        "--output", "interrupted"], cwd=root,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 15
                while not (directory / "steps.csv").exists():
                    assert process.poll() is None, process.stderr.read()
                    assert time.monotonic() < deadline, "output session did not start"
                    time.sleep(.01)
                process.terminate()
                _, errors = process.communicate(timeout=15)
                assert process.returncode == 130, (process.returncode, errors)
                interrupted = json.loads((directory / "run-summary.json").read_text(encoding="utf-8"))
                assert interrupted["status"] == interrupted["solveStatus"] == "interrupted"
                assert interrupted["lastAcceptedStep"] == interrupted["lastPersistedStep"]
                assert not Path(str(directory) + ".emberfield-lock").exists()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
    print("CLI defaults, strict paths, ASCII/raw VTU, actual dt, scheduling, table prefixes and numerical failure: passed")


if __name__ == "__main__":
    main()
