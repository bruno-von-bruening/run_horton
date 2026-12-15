"""Plain Python functions included verbatim in generated HORTON-Part jobs."""

# Python standard library
import contextlib
from types import SimpleNamespace
import gzip
import logging
import lzma
import pathlib
import shutil
import sys
import tempfile
import time
import warnings

try:
    import resource
except ImportError:
    resource = None

# Third-party packages
import numpy as np
import ruamel.yaml
import ruamel.yaml.comments
import threadpoolctl
import yaml

# Grid and IOData
import grid
import grid.utils
import iodata
import iodata.periodic
import horton_part
from gbasis.evals.density import evaluate_density as sample_density
from gbasis.wrappers import from_iodata

logger = logging.getLogger("qcp_run_horton")


def report_progress(message):
    # Mirror messages through the runner's logger or print them in a standalone job.
    if logger.isEnabledFor(logging.INFO) and logger.hasHandlers():
        logger.info(message)
    else:
        print(message, flush=True)


def report_electron_count(integrated, expected):
    # Compare against the independently supplied wavefunction count, including for charged systems.
    if expected is None or not np.isfinite(expected):
        warnings.warn(f"Integrated electron count {integrated:.10f} e, expected count unavailable.",
                      RuntimeWarning, stacklevel=2)
        return
    error = abs(integrated - expected)
    message = (f"Electron count: integrated {integrated:.10f} e, expected {expected:.10f} e, "
               f"absolute error {error:.6g} e (tolerance 0.0001 e).")
    if error < 1e-4:
        report_progress(f"INFO {message}")
    else:
        warnings.warn(message, RuntimeWarning, stacklevel=2)


class Timer:
    """Record cumulative wall time in seconds for each named job section."""

    def __init__(self):
        self.timings = {}
        self.wall_start = time.perf_counter()
        self.cpu_start = time.process_time()

    def resource_usage(self):
        # CPU time includes all threads of the calculation process.
        usage = dict(wall_seconds=time.perf_counter() - self.wall_start,
                     cpu_seconds=time.process_time() - self.cpu_start)
        if resource is not None and sys.platform in ("linux", "darwin"):
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            usage["process_peak_rss_bytes"] = peak * 1024 if sys.platform == "linux" else peak
        return usage

    @contextlib.contextmanager
    def time(self, name):
        report_progress(f"START SECTION: {name}")
        start = time.perf_counter()
        try:
            yield start
        finally:
            elapsed = time.perf_counter() - start
            self.timings[name] = self.timings.get(name, 0.0) + elapsed
            report_progress(f"DONE SECTION: took {elapsed:.1f} [s]!")


def unpack_wavefunction(path, directory):
    """Prepare a plain wavefunction in the wrapper's input directory."""
    opener = {".xz": lzma.open, ".gz": gzip.open}.get(path.suffix.lower())
    if opener is None:
        return path

    # Publish the complete unpacked input before handing its path to IOData.
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / path.stem
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
        staging = pathlib.Path(output.name)
        try:
            with opener(path, "rb") as source:
                shutil.copyfileobj(source, output)
            output.close()
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
    return destination


def load_wavefunction(filename):
    # Direct wrapper runs only need their unpacked input while IOData reads it.
    path = pathlib.Path(filename)
    if path.suffix.lower() not in (".gz", ".xz"):
        return iodata.load_one(str(path))
    with tempfile.TemporaryDirectory() as directory:
        return iodata.load_one(str(unpack_wavefunction(path, pathlib.Path(directory))))


def make_pro_atom_basis(custom_basis_data):
    # Expand a shared initial population to the number of functions for each element.
    if custom_basis_data is not None:
        initials = custom_basis_data["initials"]
        expanded = {}
        for number, exponents in custom_basis_data["exponents"].items():
            value = initials[number] if isinstance(initials, dict) else initials
            expanded[number] = [value] * len(exponents) if isinstance(value, (int, float)) else value
        return {**custom_basis_data, "initials": expanded}

    # Recover the built-in GISA Gaussian basis from the installed HORTON-Part.
    basis = horton_part.ExpBasisFuncHelper.from_function_type("gauss")
    basis_data = dict(
        exponents_orders=basis.orders,
        exponents=basis.exponents,
        initials=basis.initials,
    )
    return basis_data


def warn_radial_density(basis, numbers, coordinates, points, density, cutoff):
    """Warn where a pro-atom primitive survives below the molecular density cutoff."""
    # The partition inherits HORTON-Part's DENSITY_CUTOFF. Compare at identical molecular points.
    count = 0
    largest = 0.0
    block_size = 8192
    for start in range(0, len(density), block_size):
        batch = slice(start, start + block_size)
        negligible = np.abs(density[batch]) < cutoff
        if not np.any(negligible):
            continue
        tail_points = points[batch][negligible]
        maximum = np.zeros(len(tail_points))
        for number, center in zip(numbers, coordinates):
            radii = np.linalg.norm(tail_points - center, axis=1)
            for shell in range(basis.get_nshell(number)):
                values = basis.compute_proshell_dens(number, shell, 1.0, radii)
                np.maximum(maximum, np.abs(values), out=maximum)

        # Count each point once, including points reached by several shells or atoms.
        count += np.count_nonzero(maximum >= cutoff)
        largest = max(largest, float(maximum.max()))
    if count:
        warnings.warn(
            f"Radial basis tail mismatch on {count} of {len(density)} molecular grid points: "
            f"|molecular density| < {cutoff:.2g} e/bohr^3 while at least one unit-population "
            f"pro-atom primitive reaches the cutoff (largest {largest:.3g} e/bohr^3). "
            "This can cause numerical problems in the stockholder fit.",
            RuntimeWarning, stacklevel=2)


def inline_basis_lists(value):
    # Keep the mapping by element and print each primitive list on one line.
    if isinstance(value, dict):
        return {key: inline_basis_lists(item) for key, item in value.items()}
    if isinstance(value, list):
        value = ruamel.yaml.comments.CommentedSeq(value)
        value.fa.set_flow_style()
    return value


def write_component_order(stream, key, kind, lmax):
    # Keep the labels in a flat YAML list with one annotated line per rank.
    stream.write(f"  {key}: [\n")
    for rank in range(lmax + 1):
        indices = grid.utils.generate_orders_horton_order(rank, kind)
        if kind == "pure":
            labels = [f"Q_{degree}{abs(m)}{'s' if m < 0 else 'c'}" for degree, m in indices]
        else:
            labels = ["x" * nx + "y" * ny + "z" * nz or "charge" for nx, ny, nz in indices]
        row = ", ".join(f"'{label}'" for label in labels)
        stream.write(f"    {row},  # rank {rank}\n")
    stream.write("  ]\n")


def write_distributed_multipoles(partition, method, filename):
    # Define the units, origin, and notation shared by all sites.
    convention = dict(
        coordinates="Cartesian xyz in bohr",
        origin="atomic site",
        charge_unit="e",
        moment_unit="e * bohr^l",
        spherical="Stone real solid harmonics (c = cosine, s = sine, m = 0 uses c)",
        cartesian="Cartesian monomials in HORTON order (xy = x times y)",
    )

    # Store each site's charge and both moment representations in the same record.
    symbols = [iodata.periodic.num2sym[number] for number in partition.numbers]
    sites = []
    for i, symbol in enumerate(symbols):
        sites.append(dict(
            element=symbol,
            atomic_number=int(partition.numbers[i]),
            coordinates=partition.coordinates[i].tolist(),
            charge=float(partition["charges"][i]),
            spherical=partition["pure_multipoles"][i].tolist(),
            cartesian=partition["cartesian_multipoles"][i].tolist(),
        ))
    # Write both component lists under convention, followed by the full-precision site data.
    with pathlib.Path(filename).open("w", encoding="utf-8") as stream:
        header = dict(method=method, lmax=partition.lmax, convention=convention)
        yaml.safe_dump(header, stream, sort_keys=False)
        write_component_order(stream, "spherical_order", "pure", partition.lmax)
        write_component_order(stream, "cartesian_order", "cartesian", partition.lmax)
        yaml.safe_dump({"sites": sites}, stream, sort_keys=False)


def initial_coefficients(partition, site):
    # MBIS initializes alternating shell populations and exponents.
    if isinstance(partition, horton_part.MBISWPart):
        return horton_part.get_initial_mbis_propars(partition.numbers[site])[::2].tolist()

    # LISA and GISA retain the normalized populations from before the first update.
    start, end = partition._ranges[site:site + 2]
    return partition.initial_propars_modified[start:end].tolist()


def partition_converged(partition):
    return bool(partition["change"] < partition._threshold)


def fitted_shells(partition, number, fitted):
    # MBIS fits alternating populations and exponents; LISA and GISA fit populations.
    if isinstance(partition, horton_part.MBISWPart):
        populations, exponents = fitted.reshape(-1, 2).T
        return np.ones_like(exponents), exponents, populations
    return partition.bs_helper.orders[number], partition.bs_helper.exponents[number], fitted


def horton_weight_data(partition):
    # Use the per-atom bs_info tables from HORTON-Part's density decomposition.
    data = dict(
        method=partition.name,
        numbers=partition.numbers.tolist(),
        coordinates=partition.coordinates.tolist(),
        coordinate_unit="bohr",
        bs_info_columns=["order", "exponent", "population"],
        initial_coefficients=[initial_coefficients(partition, i) for i in range(partition.natom)],
        converged=partition_converged(partition),
    )
    propars = np.asarray(partition["propars"])
    for i, number in enumerate(partition.numbers):
        start, end = partition._ranges[i:i + 2]
        fitted = propars[start:end]
        orders, exponents, populations = fitted_shells(partition, number, fitted)
        data[f"bs_info_{i}"] = np.column_stack((orders, exponents, populations)).tolist()

    return data


def write_results_manifest(filename, results):
    # Describe the input digest beside its value in the results YAML.
    manifest = ruamel.yaml.comments.CommentedMap(results)
    manifest.yaml_add_eol_comment("SHA-256 of the validated input configuration.", key="hash_of_config_file")
    writer = ruamel.yaml.YAML()
    # Keep scientific-notation settings numeric in both PyYAML and ruamel.yaml.
    writer.version = (1, 1)
    writer.width = 2**31 - 1
    writer.dump(manifest, pathlib.Path(filename))


def load_grid_and_density(filename, mol):
    """Load the molecular grid, sampled density, and molecular quadrature weights."""
    with np.load(filename, allow_pickle=False) as archive:
        # Compare the recorded identities before using the saved quadrature.
        metadata = yaml.safe_load(archive["provenance_yaml"].item())
        for key, expected in reproducibility_settings["checkpoint_hashes"].items():
            if archive[key].item() != expected or metadata.get(key) != expected:
                raise ValueError(f"{key} mismatched in density file {filename}")
        if metadata["grid"] != grid_settings:
            raise ValueError(f"Grid settings mismatched in density file {filename}")

        # Match the grid to the FCHK molecule and retain the archived point order.
        for key in ("atnums", "atcoords", "atcorenums"):
            if not np.array_equal(archive[key], getattr(mol, key)):
                raise ValueError(f"{key} mismatched in density file {filename}")

        # Recover the shell sizes and original orientation of each atomic grid.
        atoms = []
        rotate = grid_settings["rotate"]
        for index, center in enumerate(mol.atcoords):
            prefix = f"atom{index}/"
            radial = grid.OneDGrid(archive[prefix + "rgrid/points"], archive[prefix + "rgrid/weights"])
            sizes = np.diff(archive[prefix + "shell_idxs"])
            atoms.append(grid.AtomGrid(radial, sizes=sizes, center=center, rotate=rotate))
        molecular_grid = grid.MolGrid(mol.atnums, atoms, archive["aim_weights"], store=True)

        density = archive["density"]
        if density.shape != (molecular_grid.size,) or not np.isfinite(density).all():
            raise ValueError(f"Expected one finite density value per grid point in {filename}")
        if not np.array_equal(archive["weights"], molecular_grid.weights):
            raise ValueError(f"Molecular quadrature weights mismatched in density file {filename}")
        return SimpleNamespace(grid=molecular_grid, density=density, weights=molecular_grid.weights)


def _compute_density(mol):
    """Reproduce the grid and density in memory from the FCHK."""
    with timer.time("Building molecular grid"):
        molecular_grid = build_grid(mol, grid_settings)
    block_size = reproducibility_settings.get("sampled_block_size") or part_settings["kernel_settings"]["density_block_size"]
    density = _sample_density(mol, molecular_grid, block_size)
    return SimpleNamespace(grid=molecular_grid, density=density, weights=molecular_grid.weights)


def _sample_density(mol, grid, block_size):
    """Reproduce checkpoint samples with GBasis when running the standalone file."""

    # Prefer the correlated spin-summed density when the FCHK contains one.
    for key in ("post_scf_ao", "post_scf", "scf"):
        if key in mol.one_rdms:
            matrix = mol.one_rdms[key]
            break
    else:
        raise ValueError("The wavefunction contains no spin-summed density matrix")

    # Bound the GBasis workspace when no batch size was requested.
    points = grid.points
    density = np.empty(len(points), dtype=np.result_type(matrix, np.float64))
    if block_size is None:
        bytes_per_point = 2 * matrix.shape[0] * density.itemsize
        block_size = max(1, min(8192, (64 * 1024**2) // bytes_per_point))
    elif isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("density_block_size must be a positive integer")
    block_size = int(block_size)

    # Prepare the AO basis once and sample each block in the original grid order.
    with timer.time(f"Evaluating electron density on {len(points)} grid points in blocks of up to {block_size}") as started:
        basis = from_iodata(mol)
        for start in range(0, len(points), block_size):
            batch = slice(start, start + block_size)
            density[batch] = sample_density(matrix, basis, points[batch])

            # Estimate the remaining time once, including a partial final block in the count.
            if start == 0:
                remaining_blocks = (len(points) - 1) // block_size
                remaining_seconds = (time.perf_counter() - started) * remaining_blocks
                report_progress(f"Estimate after first block ({remaining_blocks} blocks remaining): "
                                f"this section will take another {remaining_seconds:.1f} [s]!")
    return density


def partition_workflow():
    # Set up logging and timing for the job.
    logger = logging.getLogger("qcp_run_horton")
    timer = Timer()
    with threadpoolctl.threadpool_limits(limits=part_settings["hardware_setup"]["num_threads"]):
        # The FCHK supplies the molecule for both density paths.
        with timer.time("Loading wavefunction"):
            mol = iodata.load_one(str(script_directory / density_settings["wave_function"]["wfn_file"]))

        # Load density (usually should be provided but included _compute_density for reprodubility)
        sources = dict(density_settings, density_file=None)
        result_files = dict(output_files)
        if density_drop is None:
            sampled = _compute_density(mol)
        else:
            density_path = script_directory / density_drop
            with timer.time("Loading evaluated density and molecular grid"):
                sampled = load_grid_and_density(density_path, mol)
            sources["density_file"] = result_files["density"] = str(density_path)

        # Compute electro count and raise warning if deviating from integer!
        report_electron_count(np.dot(sampled.weights, sampled.density), mol.nelec)

        # Initialize the selected partition and check its pro-atom tails.
        partition = create_job_partition()

        # Fit the weights, then compute atomic moments with the fitted partition.
        with timer.time(f"Optimizing {part_settings['method']} partition weights"):
            partition.do_partitioning()

        write_results(partition, sources, result_files)
