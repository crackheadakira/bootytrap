//! File-format operations for preparing the shader corpus.

mod carve;
mod fspx_names;

pub use carve::{carve, program_keys};
pub use fspx_names::{write_fspx_names, NameReport};
