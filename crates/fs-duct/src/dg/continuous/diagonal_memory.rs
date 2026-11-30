//! Exact block elimination for the frozen viscothermal harmonic solve.
use super::*;

pub(super) struct DiagonalMemoryFactor<'a> {
    field: LuComplex,
    field_size: usize,
    pivots: Vec<C64>,
    generator: &'a [f64],
    scale: f64,
}

impl DiagonalMemoryFactor<'_> {
    pub(super) fn solve(
        &self,
        rhs: &mut [C64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), DuctError> {
        let dimension = rhs.len();
        let (field, memory) = rhs.split_at_mut(self.field_size);
        for ((index, &drive), &pivot) in (self.field_size..dimension)
            .zip(memory.iter())
            .zip(&self.pivots)
        {
            poll(cancelled)?;
            let eliminated = drive / pivot;
            for (i, value) in field.iter_mut().enumerate() {
                *value =
                    *value + eliminated.scale(self.generator[i * dimension + index] / self.scale);
            }
        }
        self.field
            .solve_with_cancel(field, &mut *cancelled)
            .map_err(lu_error)?;
        for ((index, drive), &pivot) in (self.field_size..dimension).zip(memory).zip(&self.pivots) {
            poll(cancelled)?;
            let row = &self.generator[index * dimension..index * dimension + self.field_size];
            for (&entry, &state) in row.iter().zip(field.iter()) {
                *drive = *drive + state.scale(entry / self.scale);
            }
            *drive = *drive / pivot;
        }
        Ok(())
    }
}

impl<M: DgMedium> DgContinuous<'_, M> {
    pub(super) fn factor_diagonal_memory(
        &self,
        omega_rad_s: f64,
        scale: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<DiagonalMemoryFactor<'_>>, DuctError> {
        let dimension = self.dimension();
        let field_size = 2 * self.duct.field_dofs;
        if self.duct.viscothermal.is_none() || field_size >= dimension {
            return Ok(None);
        }
        let generator = self.generator_per_s();
        let frequency = -omega_rad_s / scale;
        let mut memory_pivots = Vec::with_capacity(dimension - field_size);
        for index in field_size..dimension {
            poll(cancelled)?;
            let row = &generator[index * dimension..(index + 1) * dimension];
            if row[index] >= 0.0
                || row[field_size..]
                    .iter()
                    .enumerate()
                    .any(|(column, &entry)| field_size + column != index && entry != 0.0)
            {
                return Ok(None);
            }
            let pivot = C64::new(-row[index] / scale, frequency);
            if !finite(pivot) || pivot == C64::ZERO {
                return Ok(None);
            }
            memory_pivots.push(pivot);
        }

        let mut matrix = Vec::with_capacity(field_size * field_size);
        for i in 0..field_size {
            let row = &generator[i * dimension..(i + 1) * dimension];
            for (j, &entry) in row[..field_size].iter().enumerate() {
                matrix.push(C64::new(
                    -entry / scale,
                    if i == j { frequency } else { 0.0 },
                ));
            }
        }
        // For sI-L with diagonal memory block D, the field factor uses the
        // Schur complement A_f − A_fm D^-1 A_mf.
        let mut memory_to_field = vec![C64::ZERO; field_size];
        for (index, &pivot) in (field_size..dimension).zip(&memory_pivots) {
            poll(cancelled)?;
            let row = &generator[index * dimension..index * dimension + field_size];
            for (arm, &entry) in memory_to_field.iter_mut().zip(row) {
                *arm = C64::from_re(entry / scale) / pivot;
            }
            for (i, row) in matrix.chunks_exact_mut(field_size).enumerate() {
                let coupling = generator[i * dimension + index] / scale;
                for (entry, &arm) in row.iter_mut().zip(&memory_to_field) {
                    *entry = *entry - arm.scale(coupling);
                }
            }
        }
        if matrix.iter().any(|&entry| !finite(entry)) {
            return Ok(None);
        }
        let field = match lu_complex_with_cancel(&matrix, field_size, cancelled) {
            Ok(factor) => factor,
            Err(LuComplexError::Singular { .. }) => return Ok(None),
            Err(error) => return Err(lu_error(error)),
        };
        Ok(Some(DiagonalMemoryFactor {
            field,
            field_size,
            pivots: memory_pivots,
            generator,
            scale,
        }))
    }
}
