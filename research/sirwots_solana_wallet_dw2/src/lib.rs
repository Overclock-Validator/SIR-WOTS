#![cfg_attr(not(feature = "std"), no_std)]

pub mod codec;
pub mod recovery;
pub mod sha256;
#[cfg(not(feature = "solana-sbf"))]
pub mod signer;
pub mod slh_dsa_128s;
pub mod solana_program;
pub mod wallet;
pub mod windowed;
pub mod wire;

#[cfg(all(not(feature = "std"), not(test)))]
#[panic_handler]
fn sbf_panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}
