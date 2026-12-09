def independent_checks(instance, scenario, result):
    errors = []
    routes = list(instance.jobs)
    release = {j: 0.0 for j in range(len(routes))}
    outages = {m: [] for m in range(instance.n_machines)}
    starts = {}
    for e in sorted(scenario["events"], key=lambda e: e["time"]):
        if e["type"] == "ORDER_RELEASED":
            release[len(routes)] = e["time"]
            routes.append(
                [
                    {int(m): float(p) for m, p in opts.items()}
                    for opts in e["operations"]
                ]
            )
        elif e["type"] == "MACHINE_FAILED_TEMP":
            starts[e["machine"]] = e["time"]
        elif e["type"] == "MACHINE_RECOVERED":
            outages[e["machine"]].append((starts.pop(e["machine"]), e["time"]))
    rows = result.actual_schedule
    keys = [(r["job"], r["position"]) for r in rows]
    expected = {(j, p) for j, route in enumerate(routes) for p in range(len(route))}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        errors.append("operation coverage")
    by_key = {(r["job"], r["position"]): r for r in rows}
    by_machine = {m: [] for m in outages}
    for r in rows:
        j, p, m = r["job"], r["position"], r["machine"]
        key = (j, p)
        if m not in routes[j][p]:
            errors.append(f"incompatible {key}")
            continue
        seg = r["processing_segments"]
        if abs(sum(v - u for u, v in seg) - routes[j][p][m]) > 1e-4:
            errors.append(f"work conservation {key}")
        if (
            not seg
            or abs(seg[0][0] - r["start"]) > 1e-5
            or abs(seg[-1][1] - r["finish"]) > 1e-5
        ):
            errors.append(f"segment endpoints {key}")
        if r["start"] < release[j] - 1e-5:
            errors.append(f"release {key}")
        if (
            p
            and (j, p - 1) in by_key
            and r["start"] < by_key[j, p - 1]["finish"] - 1e-5
        ):
            errors.append(f"precedence {key}")
        for n, (u, v) in enumerate(seg):
            if v < u - 1e-5 or (n and u < seg[n - 1][1] - 1e-5):
                errors.append(f"segment order {key}")
            if any(min(v, y) - max(u, x) > 1e-4 for x, y in outages[m]):
                errors.append(f"fault processing {key}")
            by_machine[m].append((u, v, key))

        for left, right in zip(seg, seg[1:]):
            if not any(
                abs(left[1] - x) < 1e-4 and abs(right[0] - y) < 1e-4
                for x, y in outages[m]
            ):
                errors.append(f"nonfault interruption {key}")
    for m, segments in by_machine.items():
        segments.sort()
        for a, c in zip(segments, segments[1:]):
            if a[1] > c[0] + 1e-4:
                errors.append(f"machine overlap {m}")
    if result.final_status != "COMPLETED" or result.violation_count:
        errors.extend(result.violations or [result.final_status])
    return errors
