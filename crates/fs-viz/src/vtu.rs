//! Deterministic VTU (VTK Unstructured Grid XML) export and independent verification.
//!
//! Bead: `frankensim-extreal-program-f85xj.6.8`
//!
//! Provides canonical, bit-reproducible VTU XML emission for 3D unstructured meshes
//! and solution fields (conduction temperatures, heat flux vectors, material IDs,
//! pressure, velocity) compatible with ParaView, VisIt, and standard CAE post-processors.
//! Includes an independent reader/checker that validates mesh topology, array bounds,
//! finite values, and extrema.

use fs_blake3::{ContentHash, hash_domain};
use std::fmt::Write as _;

/// Standard VTK Cell Types (VTK 4.2+ / XML).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CellType {
    Vertex = 1,
    PolyVertex = 2,
    Line = 3,
    PolyLine = 4,
    Triangle = 5,
    TriangleStrip = 6,
    Polygon = 7,
    Pixel = 8,
    Quad = 9,
    Tetra = 10,
    Voxel = 11,
    Hexahedron = 12,
    Wedge = 13,
    Pyramid = 14,
    /// Ten-node tetrahedron: the corners, then the midpoints of edges 0-1, 1-2, 2-0, 0-3, 1-3
    /// and 2-3 (the order of an Abaqus `C3D10`).
    QuadraticTetra = 24,
    /// Twenty-node hexahedron: the corners, then the midpoints of edges 0-1, 1-2, 2-3, 3-0,
    /// 4-5, 5-6, 6-7, 7-4, 0-4, 1-5, 2-6 and 3-7 (the order of an Abaqus `C3D20`).
    QuadraticHexahedron = 25,
}

impl CellType {
    /// Return the integer type ID.
    #[must_use]
    pub const fn type_id(self) -> u8 {
        self as u8
    }

    /// Parse a cell type from its VTK integer ID.
    #[must_use]
    pub const fn from_type_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::Vertex),
            2 => Some(Self::PolyVertex),
            3 => Some(Self::Line),
            4 => Some(Self::PolyLine),
            5 => Some(Self::Triangle),
            6 => Some(Self::TriangleStrip),
            7 => Some(Self::Polygon),
            8 => Some(Self::Pixel),
            9 => Some(Self::Quad),
            10 => Some(Self::Tetra),
            11 => Some(Self::Voxel),
            12 => Some(Self::Hexahedron),
            13 => Some(Self::Wedge),
            14 => Some(Self::Pyramid),
            24 => Some(Self::QuadraticTetra),
            25 => Some(Self::QuadraticHexahedron),
            _ => None,
        }
    }

    /// Expected number of points for fixed-size cell types.
    #[must_use]
    pub const fn fixed_point_count(self) -> Option<usize> {
        match self {
            Self::Vertex => Some(1),
            Self::Line => Some(2),
            Self::Triangle => Some(3),
            Self::Pixel | Self::Quad | Self::Tetra => Some(4),
            Self::Pyramid => Some(5),
            Self::Wedge => Some(6),
            Self::Voxel | Self::Hexahedron => Some(8),
            Self::QuadraticTetra => Some(10),
            Self::QuadraticHexahedron => Some(20),
            Self::PolyVertex | Self::PolyLine | Self::Polygon | Self::TriangleStrip => None,
        }
    }
}

/// Association of a data array with mesh elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataAssociation {
    PointData,
    CellData,
}

/// Data types supported in VTK DataArray elements.
#[derive(Debug, Clone, PartialEq)]
pub enum DataValues {
    Float64(Vec<f64>),
    Float32(Vec<f32>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    UInt8(Vec<u8>),
}

impl DataValues {
    /// Number of scalar elements in the array.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Float64(v) => v.len(),
            Self::Float32(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::UInt8(v) => v.len(),
        }
    }

    /// Whether the array is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// VTK data type name.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Float64(_) => "Float64",
            Self::Float32(_) => "Float32",
            Self::Int32(_) => "Int32",
            Self::Int64(_) => "Int64",
            Self::UInt8(_) => "UInt8",
        }
    }
}

/// A named data array associated with points or cells.
#[derive(Debug, Clone, PartialEq)]
pub struct DataArray {
    pub name: String,
    pub association: DataAssociation,
    pub components: usize,
    pub unit: Option<String>,
    pub values: DataValues,
}

impl DataArray {
    /// Create a new scalar float64 array.
    #[must_use]
    pub fn new_point_scalar(name: impl Into<String>, values: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            association: DataAssociation::PointData,
            components: 1,
            unit: None,
            values: DataValues::Float64(values),
        }
    }

    /// Create a new 3-component vector float64 array on points.
    #[must_use]
    pub fn new_point_vector(name: impl Into<String>, vectors: &[[f64; 3]]) -> Self {
        let mut flat = Vec::with_capacity(vectors.len() * 3);
        for v in vectors {
            flat.extend_from_slice(v);
        }
        Self {
            name: name.into(),
            association: DataAssociation::PointData,
            components: 3,
            unit: None,
            values: DataValues::Float64(flat),
        }
    }

    /// Create a new cell scalar float64 array.
    #[must_use]
    pub fn new_cell_scalar(name: impl Into<String>, values: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            association: DataAssociation::CellData,
            components: 1,
            unit: None,
            values: DataValues::Float64(values),
        }
    }

    /// Create a new cell int32 array (e.g. RegionId / MaterialIndex).
    #[must_use]
    pub fn new_cell_int32(name: impl Into<String>, values: Vec<i32>) -> Self {
        Self {
            name: name.into(),
            association: DataAssociation::CellData,
            components: 1,
            unit: None,
            values: DataValues::Int32(values),
        }
    }

    /// Attach a physical unit label.
    #[must_use]
    pub fn with_unit(mut self, unit: impl Into<String>) -> Self {
        self.unit = Some(unit.into());
        self
    }
}

/// An unstructured grid representing 3D geometry and solution fields.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UnstructuredGrid {
    /// 3D Coordinates of points [x, y, z].
    pub points: Vec<[f64; 3]>,
    /// Connectivity list of vertex indices for all cells.
    pub cells_connectivity: Vec<i64>,
    /// Cumulative offsets into connectivity (one per cell).
    pub cells_offsets: Vec<i64>,
    /// Cell type IDs (one per cell).
    pub cells_types: Vec<u8>,
    /// Data arrays (point data and cell data).
    pub arrays: Vec<DataArray>,
}

/// Errors during VTU validation or serialization.
/// Errors arising from VTU grid validation or parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VtuError {
    /// The grid contains zero points.
    EmptyGrid,
    /// A coordinate component is NaN or infinite.
    NonFinitePointCoordinate {
        /// Point index.
        index: usize,
        /// Coordinate axis (0=x, 1=y, 2=z).
        component: usize,
    },
    /// A float field value is NaN or infinite.
    NonFiniteFieldValue {
        /// Name of the array.
        array: String,
        /// Element index.
        index: usize,
    },
    /// A cell references a point index out of bounds.
    InvalidCellIndex {
        /// Cell index.
        cell: usize,
        /// Point index referenced.
        point_index: i64,
        /// Maximum points in the mesh.
        max_points: usize,
    },
    /// Unrecognized VTK cell type ID.
    InvalidCellType {
        /// Cell index.
        cell: usize,
        /// VTK type ID byte.
        type_id: u8,
    },
    /// Number of points in cell connectivity does not match the cell type requirement.
    CellPointCountMismatch {
        /// Cell index.
        cell: usize,
        /// Expected points for the type.
        expected: usize,
        /// Points found in connectivity.
        found: usize,
    },
    /// Length of cell offsets array does not match cell count.
    OffsetsMismatch {
        /// Expected cell count.
        expected_cells: usize,
        /// Offsets array length.
        found_offsets: usize,
    },
    /// Length of cell types array does not match cell count.
    TypesMismatch {
        /// Expected cell count.
        expected_cells: usize,
        /// Types array length.
        found_types: usize,
    },
    /// Offsets are not strictly monotonically increasing.
    OffsetsNotMonotonic {
        /// Cell index.
        cell: usize,
        /// Previous offset value.
        prev: i64,
        /// Current offset value.
        current: i64,
    },
    /// A cell offset points beyond the available connectivity entries.
    ConnectivityOffsetOutOfBounds {
        /// Cell whose cumulative offset is invalid.
        cell: usize,
        /// Cumulative connectivity offset declared by the cell.
        offset: i64,
        /// Number of available connectivity entries.
        connectivity_len: usize,
    },
    /// The final cell offset does not consume the complete connectivity array.
    ConnectivityLengthMismatch {
        /// Number of connectivity entries referenced by all cells.
        referenced: usize,
        /// Number of connectivity entries actually present.
        available: usize,
    },
    /// Array length does not match expected point or cell count.
    ArrayLengthMismatch {
        /// Array name.
        array: String,
        /// Expected scalar items.
        expected: usize,
        /// Actual scalar items found.
        found: usize,
    },
    /// Duplicate array name within PointData or CellData.
    DuplicateArrayName {
        /// Name of the duplicate array.
        name: String,
    },
    /// Array declared with zero components per item.
    ZeroComponents {
        /// Array name.
        array: String,
    },
    /// The entity count times the component count cannot be represented.
    ArrayItemCountOverflow {
        /// Array name.
        array: String,
        /// Number of points or cells carrying the array.
        entities: usize,
        /// Components declared per entity.
        components: usize,
    },
    /// XDMF export requires at least one cell topology element.
    EmptyXdmfTopology,
    /// The VTK cell has no lossless XDMF topology representation in this writer.
    UnsupportedXdmfCellType {
        /// Cell index.
        cell: usize,
        /// VTK type ID byte.
        type_id: u8,
    },
    /// Text destined for XML contains a character forbidden by XML 1.0.
    InvalidXmlCharacter {
        /// XML field carrying the invalid text.
        context: &'static str,
        /// UTF-8 byte offset of the invalid character.
        index: usize,
        /// Unicode scalar value of the invalid character.
        codepoint: u32,
    },
    /// XML syntax or formatting parse error.
    ParseError {
        /// Error details.
        detail: String,
    },
}

impl std::fmt::Display for VtuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyGrid => write!(f, "unstructured grid has zero points"),
            Self::NonFinitePointCoordinate { index, component } => {
                write!(
                    f,
                    "point {index} component {component} is non-finite (NaN or Inf)"
                )
            }
            Self::NonFiniteFieldValue { array, index } => {
                write!(
                    f,
                    "array `{array}` at index {index} contains non-finite float"
                )
            }
            Self::InvalidCellIndex {
                cell,
                point_index,
                max_points,
            } => {
                write!(
                    f,
                    "cell {cell} references point index {point_index} >= {max_points}"
                )
            }
            Self::InvalidCellType { cell, type_id } => {
                write!(f, "cell {cell} has unknown VTK cell type ID {type_id}")
            }
            Self::CellPointCountMismatch {
                cell,
                expected,
                found,
            } => {
                write!(f, "cell {cell} expects {expected} points, found {found}")
            }
            Self::OffsetsMismatch {
                expected_cells,
                found_offsets,
            } => {
                write!(
                    f,
                    "expected {expected_cells} offsets, found {found_offsets}"
                )
            }
            Self::TypesMismatch {
                expected_cells,
                found_types,
            } => {
                write!(
                    f,
                    "expected {expected_cells} cell types, found {found_types}"
                )
            }
            Self::OffsetsNotMonotonic {
                cell,
                prev,
                current,
            } => {
                write!(f, "offset for cell {cell} ({current}) <= previous ({prev})")
            }
            Self::ConnectivityOffsetOutOfBounds {
                cell,
                offset,
                connectivity_len,
            } => {
                write!(
                    f,
                    "cell {cell} offset {offset} exceeds connectivity length {connectivity_len}"
                )
            }
            Self::ConnectivityLengthMismatch {
                referenced,
                available,
            } => {
                write!(
                    f,
                    "cell offsets reference {referenced} connectivity entries, but {available} are present"
                )
            }
            Self::ArrayLengthMismatch {
                array,
                expected,
                found,
            } => {
                write!(
                    f,
                    "array `{array}` length mismatch: expected {expected}, found {found}"
                )
            }
            Self::DuplicateArrayName { name } => {
                write!(f, "duplicate data array name `{name}`")
            }
            Self::ZeroComponents { array } => {
                write!(f, "array `{array}` has zero components")
            }
            Self::ArrayItemCountOverflow {
                array,
                entities,
                components,
            } => {
                write!(
                    f,
                    "array `{array}` item count overflows: {entities} entities times {components} components"
                )
            }
            Self::EmptyXdmfTopology => {
                write!(f, "XDMF export requires at least one cell")
            }
            Self::UnsupportedXdmfCellType { cell, type_id } => {
                write!(
                    f,
                    "cell {cell} has VTK type ID {type_id}, which this XDMF writer cannot represent losslessly"
                )
            }
            Self::InvalidXmlCharacter {
                context,
                index,
                codepoint,
            } => {
                write!(
                    f,
                    "{context} contains XML-forbidden code point U+{codepoint:04X} at byte {index}"
                )
            }
            Self::ParseError { detail } => {
                write!(f, "VTU parse error: {detail}")
            }
        }
    }
}

impl std::error::Error for VtuError {}

impl UnstructuredGrid {
    /// Create a new empty grid.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a 3D point. Returns its index.
    pub fn add_point(&mut self, x: f64, y: f64, z: f64) -> usize {
        let index = self.points.len();
        self.points.push([x, y, z]);
        index
    }

    /// Add a cell of given type with its vertex indices.
    pub fn add_cell(&mut self, cell_type: CellType, indices: &[usize]) {
        for &idx in indices {
            self.cells_connectivity.push(idx as i64);
        }
        self.cells_offsets
            .push(self.cells_connectivity.len() as i64);
        self.cells_types.push(cell_type.type_id());
    }

    /// Add a 4-node tetrahedral cell.
    pub fn add_tetra(&mut self, i0: usize, i1: usize, i2: usize, i3: usize) {
        self.add_cell(CellType::Tetra, &[i0, i1, i2, i3]);
    }

    /// Add a 3-node triangle cell.
    pub fn add_triangle(&mut self, i0: usize, i1: usize, i2: usize) {
        self.add_cell(CellType::Triangle, &[i0, i1, i2]);
    }

    /// Add a data array.
    pub fn add_array(&mut self, array: DataArray) {
        self.arrays.push(array);
    }

    /// Number of cells.
    #[must_use]
    pub fn num_cells(&self) -> usize {
        self.cells_types.len()
    }

    /// Number of points.
    #[must_use]
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// Validate internal structural consistency and bounds.
    pub fn validate(&self) -> Result<(), VtuError> {
        if self.points.is_empty() {
            return Err(VtuError::EmptyGrid);
        }

        // Validate point coordinates
        for (i, p) in self.points.iter().enumerate() {
            for (c, &val) in p.iter().enumerate() {
                if !val.is_finite() {
                    return Err(VtuError::NonFinitePointCoordinate {
                        index: i,
                        component: c,
                    });
                }
            }
        }

        let num_cells = self.num_cells();
        if self.cells_offsets.len() != num_cells {
            return Err(VtuError::OffsetsMismatch {
                expected_cells: num_cells,
                found_offsets: self.cells_offsets.len(),
            });
        }

        // Validate offsets monotonicity and cell connectivity
        let mut prev_offset = 0i64;
        let mut prev_offset_usize = 0usize;
        for (c_idx, (&offset, &type_id)) in
            self.cells_offsets.iter().zip(&self.cells_types).enumerate()
        {
            if offset <= prev_offset {
                return Err(VtuError::OffsetsNotMonotonic {
                    cell: c_idx,
                    prev: prev_offset,
                    current: offset,
                });
            }
            let offset_usize =
                usize::try_from(offset).map_err(|_| VtuError::ConnectivityOffsetOutOfBounds {
                    cell: c_idx,
                    offset,
                    connectivity_len: self.cells_connectivity.len(),
                })?;
            if offset_usize > self.cells_connectivity.len() {
                return Err(VtuError::ConnectivityOffsetOutOfBounds {
                    cell: c_idx,
                    offset,
                    connectivity_len: self.cells_connectivity.len(),
                });
            }
            let cell_type = CellType::from_type_id(type_id).ok_or(VtuError::InvalidCellType {
                cell: c_idx,
                type_id,
            })?;
            let pts_count = offset_usize - prev_offset_usize;
            if let Some(expected) = cell_type.fixed_point_count()
                && pts_count != expected
            {
                return Err(VtuError::CellPointCountMismatch {
                    cell: c_idx,
                    expected,
                    found: pts_count,
                });
            }
            for p_idx in prev_offset_usize..offset_usize {
                let p = self.cells_connectivity[p_idx];
                if p < 0 || (p as usize) >= self.points.len() {
                    return Err(VtuError::InvalidCellIndex {
                        cell: c_idx,
                        point_index: p,
                        max_points: self.points.len(),
                    });
                }
            }
            prev_offset = offset;
            prev_offset_usize = offset_usize;
        }
        if prev_offset_usize != self.cells_connectivity.len() {
            return Err(VtuError::ConnectivityLengthMismatch {
                referenced: prev_offset_usize,
                available: self.cells_connectivity.len(),
            });
        }

        // Validate data arrays
        let mut point_names = std::collections::HashSet::new();
        let mut cell_names = std::collections::HashSet::new();
        for arr in &self.arrays {
            validate_xml_chars("data array name", &arr.name)?;
            if let Some(unit) = &arr.unit {
                validate_xml_chars("data array unit", unit)?;
            }
            let names = match arr.association {
                DataAssociation::PointData => &mut point_names,
                DataAssociation::CellData => &mut cell_names,
            };
            if !names.insert(&arr.name) {
                return Err(VtuError::DuplicateArrayName {
                    name: arr.name.clone(),
                });
            }
            if arr.components == 0 {
                return Err(VtuError::ZeroComponents {
                    array: arr.name.clone(),
                });
            }
            let entities = match arr.association {
                DataAssociation::PointData => self.points.len(),
                DataAssociation::CellData => num_cells,
            };
            let expected_items = entities.checked_mul(arr.components).ok_or_else(|| {
                VtuError::ArrayItemCountOverflow {
                    array: arr.name.clone(),
                    entities,
                    components: arr.components,
                }
            })?;
            if arr.values.len() != expected_items {
                return Err(VtuError::ArrayLengthMismatch {
                    array: arr.name.clone(),
                    expected: expected_items,
                    found: arr.values.len(),
                });
            }
            // Check finite
            match &arr.values {
                DataValues::Float64(vals) => {
                    for (i, &v) in vals.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(VtuError::NonFiniteFieldValue {
                                array: arr.name.clone(),
                                index: i,
                            });
                        }
                    }
                }
                DataValues::Float32(vals) => {
                    for (i, &v) in vals.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(VtuError::NonFiniteFieldValue {
                                array: arr.name.clone(),
                                index: i,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        Ok(())
    }
}

/// Writer for deterministic VTU XML representation.
pub struct VtuWriter;

impl VtuWriter {
    /// Export an unstructured grid to a bit-reproducible VTU XML string.
    pub fn write_ascii(grid: &UnstructuredGrid) -> Result<String, VtuError> {
        grid.validate()?;

        let mut out = String::with_capacity(16 * 1024);
        out.push_str("<?xml version=\"1.0\"?>\n");
        out.push_str("<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n");
        out.push_str("  <UnstructuredGrid>\n");
        let _ = writeln!(
            out,
            "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">",
            grid.points.len(),
            grid.num_cells()
        );

        // 1. Points
        out.push_str("      <Points>\n");
        out.push_str("        <DataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n          ");
        for (i, p) in grid.points.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{:.17e} {:.17e} {:.17e}", p[0], p[1], p[2]);
        }
        out.push_str("\n        </DataArray>\n");
        out.push_str("      </Points>\n");

        // 2. Cells
        out.push_str("      <Cells>\n");
        // Connectivity
        out.push_str(
            "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n          ",
        );
        for (i, &c) in grid.cells_connectivity.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{c}");
        }
        out.push_str("\n        </DataArray>\n");

        // Offsets
        out.push_str(
            "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n          ",
        );
        for (i, &off) in grid.cells_offsets.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{off}");
        }
        out.push_str("\n        </DataArray>\n");

        // Types
        out.push_str(
            "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ",
        );
        for (i, &t) in grid.cells_types.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{t}");
        }
        out.push_str("\n        </DataArray>\n");
        out.push_str("      </Cells>\n");

        // 3. PointData
        let point_arrays: Vec<&DataArray> = grid
            .arrays
            .iter()
            .filter(|a| a.association == DataAssociation::PointData)
            .collect();
        if !point_arrays.is_empty() {
            out.push_str("      <PointData>\n");
            for arr in point_arrays {
                Self::write_data_array(&mut out, arr);
            }
            out.push_str("      </PointData>\n");
        }

        // 4. CellData
        let cell_arrays: Vec<&DataArray> = grid
            .arrays
            .iter()
            .filter(|a| a.association == DataAssociation::CellData)
            .collect();
        if !cell_arrays.is_empty() {
            out.push_str("      <CellData>\n");
            for arr in cell_arrays {
                Self::write_data_array(&mut out, arr);
            }
            out.push_str("      </CellData>\n");
        }

        out.push_str("    </Piece>\n");
        out.push_str("  </UnstructuredGrid>\n");
        out.push_str("</VTKFile>\n");

        Ok(out)
    }

    fn write_data_array(out: &mut String, arr: &DataArray) {
        let type_name = arr.values.type_name();
        let _ = write!(out, "        <DataArray type=\"{type_name}\" Name=\"");
        push_xml_attribute_escaped(out, &arr.name);
        let _ = write!(
            out,
            "\" NumberOfComponents=\"{}\" format=\"ascii\"",
            arr.components
        );
        if let Some(unit) = &arr.unit {
            out.push_str(" Unit=\"");
            push_xml_attribute_escaped(out, unit);
            out.push('"');
        }
        out.push_str(">\n          ");
        match &arr.values {
            DataValues::Float64(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{v:.17e}");
                }
            }
            DataValues::Float32(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{v:.9e}");
                }
            }
            DataValues::Int32(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{v}");
                }
            }
            DataValues::Int64(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{v}");
                }
            }
            DataValues::UInt8(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{v}");
                }
            }
        }
        out.push_str("\n        </DataArray>\n");
    }

    /// Compute the BLAKE3 digest of the canonical VTU serialization.
    pub fn content_hash(grid: &UnstructuredGrid) -> Result<ContentHash, VtuError> {
        let xml = Self::write_ascii(grid)?;
        Ok(hash_domain("org.frankensim.vtu.ascii.v1", xml.as_bytes()))
    }
}

/// An independent offline VTU reader and checker for round-trip verification.
pub struct VtuChecker;

/// Summary report produced by the VTU checker.
#[derive(Debug, Clone, PartialEq)]
pub struct VtuReport {
    /// Total number of mesh vertices/points.
    pub num_points: usize,
    /// Total number of mesh elements/cells.
    pub num_cells: usize,
    /// Number of PointData and CellData arrays attached.
    pub array_count: usize,
    /// Axis-aligned bounding box [[x_min, x_max], [y_min, y_max], [z_min, z_max]].
    pub point_bounds: [[f64; 2]; 3],
    /// Min/max scalar extrema for each attached field array.
    pub array_extrema: Vec<(String, [f64; 2])>,
    /// Cryptographic content digest of the verified mesh.
    pub content_hash: ContentHash,
}

impl VtuChecker {
    /// Parse and independently verify a VTU XML string.
    pub fn check(xml: &str) -> Result<VtuReport, VtuError> {
        let grid = Self::parse_ascii(xml)?;
        grid.validate()?;

        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;

        for p in &grid.points {
            x_min = x_min.min(p[0]);
            x_max = x_max.max(p[0]);
            y_min = y_min.min(p[1]);
            y_max = y_max.max(p[1]);
            z_min = z_min.min(p[2]);
            z_max = z_max.max(p[2]);
        }

        let mut array_extrema = Vec::new();
        for arr in &grid.arrays {
            let mut v_min = f64::INFINITY;
            let mut v_max = f64::NEG_INFINITY;
            match &arr.values {
                DataValues::Float64(vals) => {
                    for &v in vals {
                        v_min = v_min.min(v);
                        v_max = v_max.max(v);
                    }
                }
                DataValues::Float32(vals) => {
                    for &v in vals {
                        v_min = v_min.min(f64::from(v));
                        v_max = v_max.max(f64::from(v));
                    }
                }
                DataValues::Int32(vals) => {
                    for &v in vals {
                        v_min = v_min.min(f64::from(v));
                        v_max = v_max.max(f64::from(v));
                    }
                }
                DataValues::Int64(vals) => {
                    for &v in vals {
                        v_min = v_min.min(v as f64);
                        v_max = v_max.max(v as f64);
                    }
                }
                DataValues::UInt8(vals) => {
                    for &v in vals {
                        v_min = v_min.min(f64::from(v));
                        v_max = v_max.max(f64::from(v));
                    }
                }
            }
            array_extrema.push((arr.name.clone(), [v_min, v_max]));
        }

        let content_hash = hash_domain("org.frankensim.vtu.ascii.v1", xml.as_bytes());

        Ok(VtuReport {
            num_points: grid.num_points(),
            num_cells: grid.num_cells(),
            array_count: grid.arrays.len(),
            point_bounds: [[x_min, x_max], [y_min, y_max], [z_min, z_max]],
            array_extrema,
            content_hash,
        })
    }

    /// Independent parser for ASCII VTU format.
    pub fn parse_ascii(xml: &str) -> Result<UnstructuredGrid, VtuError> {
        let mut grid = UnstructuredGrid::new();
        let piece_header = extract_opening_tag(xml, "Piece")?;
        let declared_points = parse_required_usize_attr(piece_header, "NumberOfPoints")?;
        let declared_cells = parse_required_usize_attr(piece_header, "NumberOfCells")?;

        // 1. Extract Points
        if let Some(points_content) = extract_tag_content(xml, "<Points>", "</Points>") {
            let points_array =
                find_first_data_array(&points_content, "Points")?.ok_or_else(|| {
                    VtuError::ParseError {
                        detail: "Points contains no DataArray".to_string(),
                    }
                })?;
            require_data_array_attr(&points_array, "type", "Float64", "Points")?;
            require_data_array_attr(&points_array, "Name", "Points", "Points")?;
            require_data_array_attr(&points_array, "NumberOfComponents", "3", "Points")?;
            require_data_array_attr(&points_array, "format", "ascii", "Points")?;

            let coords: Vec<f64> = points_array
                .content
                .split_whitespace()
                .map(|s| {
                    s.parse::<f64>().map_err(|e| VtuError::ParseError {
                        detail: format!("invalid point float `{s}`: {e}"),
                    })
                })
                .collect::<Result<_, _>>()?;
            if !coords.len().is_multiple_of(3) {
                return Err(VtuError::ParseError {
                    detail: format!(
                        "points coordinate count {} is not multiple of 3",
                        coords.len()
                    ),
                });
            }
            for chunk in coords.as_chunks::<3>().0 {
                grid.points.push([chunk[0], chunk[1], chunk[2]]);
            }
        }

        // 2. Extract Cells
        if let Some(cells_content) = extract_tag_content(xml, "<Cells>", "</Cells>") {
            // Connectivity
            if let Some(conn_array) = find_data_array_by_name(&cells_content, "connectivity")? {
                require_data_array_attr(&conn_array, "type", "Int64", "Cells connectivity")?;
                require_data_array_attr(&conn_array, "format", "ascii", "Cells connectivity")?;
                let indices: Vec<i64> = conn_array
                    .content
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<i64>().map_err(|e| VtuError::ParseError {
                            detail: format!("invalid connectivity int `{s}`: {e}"),
                        })
                    })
                    .collect::<Result<_, _>>()?;
                grid.cells_connectivity = indices;
            }

            // Offsets
            if let Some(offsets_array) = find_data_array_by_name(&cells_content, "offsets")? {
                require_data_array_attr(&offsets_array, "type", "Int64", "Cells offsets")?;
                require_data_array_attr(&offsets_array, "format", "ascii", "Cells offsets")?;
                let offsets: Vec<i64> = offsets_array
                    .content
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<i64>().map_err(|e| VtuError::ParseError {
                            detail: format!("invalid offset int `{s}`: {e}"),
                        })
                    })
                    .collect::<Result<_, _>>()?;
                grid.cells_offsets = offsets;
            }

            // Types
            if let Some(types_array) = find_data_array_by_name(&cells_content, "types")? {
                require_data_array_attr(&types_array, "type", "UInt8", "Cells types")?;
                require_data_array_attr(&types_array, "format", "ascii", "Cells types")?;
                let types: Vec<u8> = types_array
                    .content
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<u8>().map_err(|e| VtuError::ParseError {
                            detail: format!("invalid type u8 `{s}`: {e}"),
                        })
                    })
                    .collect::<Result<_, _>>()?;
                grid.cells_types = types;
            }
        }

        // 3. Extract PointData
        if let Some(pd_content) = extract_tag_content(xml, "<PointData>", "</PointData>") {
            parse_arrays_in_section(&pd_content, DataAssociation::PointData, &mut grid)?;
        }

        // 4. Extract CellData
        if let Some(cd_content) = extract_tag_content(xml, "<CellData>", "</CellData>") {
            parse_arrays_in_section(&cd_content, DataAssociation::CellData, &mut grid)?;
        }

        if grid.num_points() != declared_points {
            return Err(VtuError::ParseError {
                detail: format!(
                    "Piece declares {declared_points} points, but Points contains {}",
                    grid.num_points()
                ),
            });
        }
        if grid.num_cells() != declared_cells {
            return Err(VtuError::ParseError {
                detail: format!(
                    "Piece declares {declared_cells} cells, but Cells contains {} types",
                    grid.num_cells()
                ),
            });
        }

        Ok(grid)
    }
}

fn extract_tag_content(source: &str, open_tag: &str, close_tag: &str) -> Option<String> {
    let start = source.find(open_tag)? + open_tag.len();
    let end = source[start..].find(close_tag)?;
    Some(source[start..start + end].to_string())
}

struct XmlDataArray<'a> {
    header: &'a str,
    content: &'a str,
    next: usize,
}

fn parse_data_array_at<'a>(
    section: &'a str,
    array_start: usize,
    context: &str,
) -> Result<XmlDataArray<'a>, VtuError> {
    let header_end = section[array_start..]
        .find('>')
        .map(|end| array_start + end)
        .ok_or_else(|| VtuError::ParseError {
            detail: format!("unterminated DataArray tag in {context}"),
        })?;
    let content_start = header_end + 1;
    let content_end = section[content_start..]
        .find("</DataArray>")
        .map(|end| content_start + end)
        .ok_or_else(|| VtuError::ParseError {
            detail: format!("missing </DataArray> in {context}"),
        })?;
    Ok(XmlDataArray {
        header: &section[array_start..header_end],
        content: section[content_start..content_end].trim(),
        next: content_end + "</DataArray>".len(),
    })
}

fn find_data_array_start(section: &str, mut search_from: usize) -> Option<usize> {
    const ELEMENT: &str = "<DataArray";
    while let Some(relative_start) = section[search_from..].find(ELEMENT) {
        let start = search_from + relative_start;
        let name_end = start + ELEMENT.len();
        let has_element_boundary = section[name_end..]
            .chars()
            .next()
            .is_some_and(|ch| ch == '>' || ch == '/' || ch.is_ascii_whitespace());
        if has_element_boundary {
            return Some(start);
        }
        search_from = name_end;
    }
    None
}

fn find_first_data_array<'a>(
    section: &'a str,
    context: &str,
) -> Result<Option<XmlDataArray<'a>>, VtuError> {
    let Some(array_start) = find_data_array_start(section, 0) else {
        return Ok(None);
    };
    parse_data_array_at(section, array_start, context).map(Some)
}

fn find_data_array_by_name<'a>(
    section: &'a str,
    name: &str,
) -> Result<Option<XmlDataArray<'a>>, VtuError> {
    let mut search_from = 0usize;
    while let Some(array_start) = find_data_array_start(section, search_from) {
        let array = parse_data_array_at(section, array_start, "Cells")?;
        if extract_attr(array.header, "Name")?.as_deref() == Some(name) {
            return Ok(Some(array));
        }
        search_from = array.next;
    }
    Ok(None)
}

fn require_data_array_attr(
    array: &XmlDataArray<'_>,
    attr: &str,
    expected: &str,
    context: &str,
) -> Result<(), VtuError> {
    let actual = extract_attr(array.header, attr)?.ok_or_else(|| VtuError::ParseError {
        detail: format!("{context} DataArray is missing required `{attr}` attribute"),
    })?;
    if actual != expected {
        return Err(VtuError::ParseError {
            detail: format!("{context} DataArray `{attr}` must be `{expected}`, found `{actual}`"),
        });
    }
    Ok(())
}

fn parse_arrays_in_section(
    section: &str,
    assoc: DataAssociation,
    grid: &mut UnstructuredGrid,
) -> Result<(), VtuError> {
    let mut cursor = section;
    while let Some(start_pos) = find_data_array_start(cursor, 0) {
        let array = parse_data_array_at(cursor, start_pos, "field data")?;

        // Extract attributes
        let name = extract_attr(array.header, "Name")?.ok_or_else(|| VtuError::ParseError {
            detail: "field DataArray is missing required `Name` attribute".to_string(),
        })?;
        let type_name =
            extract_attr(array.header, "type")?.ok_or_else(|| VtuError::ParseError {
                detail: format!("array `{name}` is missing required `type` attribute"),
            })?;
        require_data_array_attr(&array, "format", "ascii", &format!("array `{name}`"))?;
        let components = match extract_attr(array.header, "NumberOfComponents")? {
            Some(value) => value
                .parse::<usize>()
                .map_err(|error| VtuError::ParseError {
                    detail: format!(
                        "invalid NumberOfComponents `{value}` for array `{name}`: {error}"
                    ),
                })?,
            None => 1,
        };
        let unit = extract_attr(array.header, "Unit")?;
        let content = array.content;

        let values = match type_name.as_str() {
            "Float64" => {
                let vals: Vec<f64> = content
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<f64>().map_err(|e| VtuError::ParseError {
                            detail: format!("invalid float in array `{name}`: {e}"),
                        })
                    })
                    .collect::<Result<_, _>>()?;
                DataValues::Float64(vals)
            }
            "Float32" => {
                let vals: Vec<f32> = content
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<f32>().map_err(|e| VtuError::ParseError {
                            detail: format!("invalid float in array `{name}`: {e}"),
                        })
                    })
                    .collect::<Result<_, _>>()?;
                DataValues::Float32(vals)
            }
            "Int32" => {
                let vals: Vec<i32> = content
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<i32>().map_err(|e| VtuError::ParseError {
                            detail: format!("invalid int in array `{name}`: {e}"),
                        })
                    })
                    .collect::<Result<Vec<i32>, VtuError>>()?;
                DataValues::Int32(vals)
            }
            "Int64" => {
                let vals: Vec<i64> = content
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<i64>().map_err(|e| VtuError::ParseError {
                            detail: format!("invalid int in array `{name}`: {e}"),
                        })
                    })
                    .collect::<Result<_, _>>()?;
                DataValues::Int64(vals)
            }
            "UInt8" => {
                let vals: Vec<u8> = content
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<u8>().map_err(|e| VtuError::ParseError {
                            detail: format!("invalid unsigned byte in array `{name}`: {e}"),
                        })
                    })
                    .collect::<Result<_, _>>()?;
                DataValues::UInt8(vals)
            }
            _ => {
                return Err(VtuError::ParseError {
                    detail: format!("unsupported DataArray type `{type_name}` for array `{name}`"),
                });
            }
        };

        grid.add_array(DataArray {
            name,
            association: assoc,
            components,
            unit,
            values,
        });

        cursor = &cursor[array.next..];
    }
    Ok(())
}

fn extract_attr(header: &str, attr: &str) -> Result<Option<String>, VtuError> {
    let pattern = format!("{attr}=\"");
    let mut search_from = 0usize;
    let start = loop {
        let Some(relative_start) = header[search_from..].find(&pattern) else {
            return Ok(None);
        };
        let pattern_start = search_from + relative_start;
        let has_attribute_boundary = header[..pattern_start]
            .chars()
            .next_back()
            .is_none_or(|ch| ch == '<' || ch.is_ascii_whitespace());
        if has_attribute_boundary {
            break pattern_start + pattern.len();
        }
        search_from = pattern_start + pattern.len();
    };
    let Some(end) = header[start..].find('"').map(|end| start + end) else {
        return Err(VtuError::ParseError {
            detail: format!("unterminated `{attr}` attribute"),
        });
    };
    decode_xml_entities(&header[start..end]).map(Some)
}

fn extract_opening_tag<'a>(source: &'a str, element: &str) -> Result<&'a str, VtuError> {
    let pattern = format!("<{element}");
    let mut search_from = 0usize;
    while let Some(relative_start) = source[search_from..].find(&pattern) {
        let start = search_from + relative_start;
        let name_end = start + pattern.len();
        let has_element_boundary = source[name_end..]
            .chars()
            .next()
            .is_some_and(|ch| ch == '>' || ch == '/' || ch.is_ascii_whitespace());
        if has_element_boundary {
            let end = source[name_end..]
                .find('>')
                .map(|end| name_end + end)
                .ok_or_else(|| VtuError::ParseError {
                    detail: format!("unterminated <{element}> tag"),
                })?;
            return Ok(&source[start..end]);
        }
        search_from = name_end;
    }
    Err(VtuError::ParseError {
        detail: format!("missing <{element}> tag"),
    })
}

fn parse_required_usize_attr(header: &str, attr: &str) -> Result<usize, VtuError> {
    let value = extract_attr(header, attr)?.ok_or_else(|| VtuError::ParseError {
        detail: format!("missing required `{attr}` attribute"),
    })?;
    value
        .parse::<usize>()
        .map_err(|error| VtuError::ParseError {
            detail: format!("invalid `{attr}` value `{value}`: {error}"),
        })
}

const fn is_valid_xml_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{9}' | '\u{A}' | '\u{D}' | '\u{20}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}'
    )
}

pub(super) fn validate_xml_chars(context: &'static str, value: &str) -> Result<(), VtuError> {
    for (index, ch) in value.char_indices() {
        if !is_valid_xml_char(ch) {
            return Err(VtuError::InvalidXmlCharacter {
                context,
                index,
                codepoint: ch as u32,
            });
        }
    }
    Ok(())
}

pub(super) fn push_xml_attribute_escaped(out: &mut String, value: &str) {
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' => out.push_str("&#x9;"),
            '\n' => out.push_str("&#xA;"),
            '\r' => out.push_str("&#xD;"),
            _ => out.push(ch),
        }
    }
}

pub(super) fn push_xml_text_escaped(out: &mut String, value: &str) {
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\t' => out.push_str("&#x9;"),
            '\n' => out.push_str("&#xA;"),
            '\r' => out.push_str("&#xD;"),
            _ => out.push(ch),
        }
    }
}

fn decode_xml_entities(value: &str) -> Result<String, VtuError> {
    validate_xml_chars("XML attribute", value)?;
    let mut decoded = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(amp) = rest.find('&') {
        decoded.push_str(&rest[..amp]);
        let entity_start = amp + 1;
        let Some(entity_len) = rest[entity_start..].find(';') else {
            return Err(VtuError::ParseError {
                detail: "unterminated XML entity in attribute".to_string(),
            });
        };
        let entity_end = entity_start + entity_len;
        let entity = &rest[entity_start..entity_end];
        let ch = match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ if entity.starts_with("#x") => u32::from_str_radix(&entity[2..], 16)
                .ok()
                .and_then(char::from_u32)
                .ok_or_else(|| VtuError::ParseError {
                    detail: format!("invalid hexadecimal XML entity `&{entity};`"),
                })?,
            _ if entity.starts_with('#') => entity[1..]
                .parse::<u32>()
                .ok()
                .and_then(char::from_u32)
                .ok_or_else(|| VtuError::ParseError {
                    detail: format!("invalid decimal XML entity `&{entity};`"),
                })?,
            _ => {
                return Err(VtuError::ParseError {
                    detail: format!("unknown XML entity `&{entity};`"),
                });
            }
        };
        if !is_valid_xml_char(ch) {
            return Err(VtuError::ParseError {
                detail: format!("XML entity `&{entity};` decodes to a forbidden character"),
            });
        }
        decoded.push(ch);
        rest = &rest[entity_end + 1..];
    }
    decoded.push_str(rest);
    Ok(decoded)
}
