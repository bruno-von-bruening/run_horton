# Developer notes

## HORTON Cartesian moment order

HORTON-Part calls QC-Grid to integrate Cartesian monomials. Import
`generate_orders_horton_order` from `grid.utils` and call it with
`(rank, "cartesian")` to get the ordered triples of powers of x, y and z.
For rank two the labels are `xx, xy, xz, yy, yz, zz`. The wrapper uses this
function to write `convention.cartesian_order` in the multipoles YAML.
Compare the triples rank by rank with the labels from
`qcp_objects.convention.multipolar_ordering.CartesianComponentOrder.UPPER_TRIANGULAR`.
Rank zero is named `charge` in the YAML and `0` by qcp_objects.

The Cartesian output contains primitive moments with traces. ORIENT consumes
HORTON's separately integrated real spherical components. For a Cartesian
translation with qcp_objects, multiply each rank by its Stone factor
`(2l - 1)!! / l!` and request `keep_traces=True`. Divide by that factor to
compare the translated result to a primitive Cartesian density integral.

