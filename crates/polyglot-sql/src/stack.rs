//! Stack growth for recursive passes over the AST.

/// Runs one level of a recursive pass, on a new stack segment if less than the red zone is
/// left: the same red zone and segment size as the parser, the generator and
/// `transform_recursive`, so the deepest SQL the parser accepts cannot overflow the stack.
#[inline(always)]
pub(crate) fn maybe_grow<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "stacker")]
    {
        let red_zone = if cfg!(debug_assertions) {
            4 * 1024 * 1024
        } else {
            1024 * 1024
        };
        stacker::maybe_grow(red_zone, 8 * 1024 * 1024, f)
    }
    #[cfg(not(feature = "stacker"))]
    {
        f()
    }
}
