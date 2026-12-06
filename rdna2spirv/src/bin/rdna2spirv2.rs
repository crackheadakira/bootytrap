fn main() {
    std::process::exit(rdna2spirv::batch::run(std::env::args().collect()));
}
