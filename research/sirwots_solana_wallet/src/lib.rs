#![cfg_attr(not(feature = "std"), no_std)]

pub mod codec;
pub mod recovery;
pub mod sha256;
#[cfg(any(feature = "std", not(feature = "solana-sbf")))]
pub mod signer;
pub mod solana_program;
pub mod wallet;
pub mod wire;

#[cfg(all(not(feature = "std"), not(test)))]
#[panic_handler]
fn sbf_panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}
