"""Read the fixed-width Wannier90 test records deposited with the paper."""

import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_hr(folder, n, i, j, t):
    # HR loops over j then i. WS loops over i then j, with one or more
    # image translations for each pair. Keep both degeneracy factors.
    f = folder / "MAPbI3_hr.dat"
    with f.open("rb") as stream:
        stream.readline()
        require(int(stream.readline()) == n, "Orbital count")
        nr = int(stream.readline())
        deg = []
        while len(deg) < nr:
            line = stream.readline()
            require(line, "Incomplete HR degeneracy header")
            deg.extend(map(int, line.split()))
        start = stream.tell()
    require(len(deg) == nr and min(deg) > 0, "HR degeneracy")
    require(f.stat().st_size - start == 50 * nr * n * n, "Expected 50-byte HR records")
    hr = np.memmap(f, dtype="S15,S5,S5,S12,S12,S1", offset=start, mode="r", shape=(nr, n, n))
    w = folder / "MAPbI3_wsvec.dat"
    with w.open("rb") as stream:
        require(b"use_ws_distance=.true." in stream.readline(), "WS distance flag")
        start = stream.tell()
    # Each header (26 bytes) and multiplicity (6 bytes) occupy two 16-byte
    # rows. The newline at column 9 of the second row identifies a header.
    ws = np.memmap(w, mode="r", offset=start, dtype="u1").reshape(-1, 16)
    offset = np.flatnonzero(ws[:, 9] == 10) - 1
    require(len(offset) == nr * n * n and offset[0] == 0, "WS record count")
    counts = np.diff(offset, append=len(ws)) - 2
    require(np.all(counts > 0) and np.all(counts < 10), "WS multiplicity")
    require(np.array_equal(counts, ws[offset + 1, 14].astype(int) - 48), "WS copy counts")
    counts = counts.astype("int8")
    lines = ws.view("S16").ravel()
    out = np.zeros(len(i), dtype=np.complex128)
    pair = i * n + j
    # Compare fixed-width translations directly to avoid parsing millions of integers.
    distinct, inverse = np.unique(t, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    for block in range(nr):
        R = np.asarray(hr[block, 0, 0]["f0"].split(), dtype=int)
        check_points = {0, 1, n, n * n - 1, n * n // 2}
        for ix in check_points:
            a, b = divmod(ix, n)
            rec = hr[block, b, a]
            require(
                rec["f0"] == hr[block, 0, 0]["f0"]
                and int(rec["f1"]) == a + 1
                and int(rec["f2"]) == b + 1,
                "HR order",
            )
            line = ws[offset[block * n * n + ix] : offset[block * n * n + ix] + 2].tobytes()
            require(list(map(int, line.split()[:5])) == [*R, a + 1, b + 1], "WS order")
        wanted = np.array(["%5d%5d%5d\n" % tuple(x) for x in distinct - R], dtype="S16")[inverse]
        entries = block * n * n + pair
        cnt = counts[entries]
        first = offset[entries] + 2
        for m in range(int(cnt.max())):
            if m == 0:
                q = np.flatnonzero(lines[first] == wanted)
            else:
                more = np.flatnonzero(cnt > m)
                q = more[lines[first[more] + m] == wanted[more]]
            if len(q) == 0:
                continue
            records = hr[block, j[q], i[q]]
            vals = records["f3"].astype(float) + 1j * records["f4"].astype(float)
            out[q] += vals / deg[block] / cnt[q]
    return out


def check_spectra(path, record, case, n):
    occ, nk = int(record["num_occupied"]), int(record["path_kpoints"])
    ref = np.loadtxt(case / "MAPbI3_band.dat").reshape(n, nk, 2)[:, :, 1].T
    k = np.loadtxt(case / "MAPbI3_band.kpt", skiprows=1)[:, :3]
    with np.load(path) as z:
        np.testing.assert_array_equal(k, z["kpoints_fractional"])
        np.testing.assert_array_equal(ref[:, occ - 10 : occ + 10], z["reference_eV"])
    return nk
