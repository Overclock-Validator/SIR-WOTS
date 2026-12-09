//go:build amd64

package sirwots

// Backend selects the verification implementation.
type Backend int

const (
	// BackendAuto selects AVX-512F on Zen 5 / AVX-512 CPUs, else AVX2, else Generic.
	BackendAuto Backend = iota
	// BackendGeneric forces the portable pure-Go crypto/sha256 verifier.
	BackendGeneric
	// BackendAVX2 forces the 8-way AVX2 Plan9 assembly verifier.
	BackendAVX2
	// BackendAVX512 forces the 16-way AVX-512F Plan9 assembly verifier.
	BackendAVX512
)

func (b Backend) String() string {
	switch b {
	case BackendAuto:
		return "auto"
	case BackendGeneric:
		return "generic"
	case BackendAVX2:
		return "avx2"
	case BackendAVX512:
		return "avx512"
	default:
		return "unknown"
	}
}

// CPU feature flags detected at init() via CPUID + XGETBV.
var (
	HasAVX2    bool
	HasAVX512F bool
	HasSHANI   bool
)

//go:noescape
func cpuid(eaxArg, ecxArg uint32) (eax, ebx, ecx, edx uint32)

//go:noescape
func xgetbv() (eax, edx uint32)

func init() {
	maxBasic, _, _, _ := cpuid(0, 0)
	if maxBasic < 7 {
		return
	}
	_, _, ecx1, _ := cpuid(1, 0)
	// OSXSAVE (bit 27) and AVX (bit 28)
	if (ecx1&(1<<27)) == 0 || (ecx1&(1<<28)) == 0 {
		return
	}
	xcr0, _ := xgetbv()
	// XMM (bit 1) and YMM (bit 2) state enabled by OS
	osAVX := (xcr0 & 0x6) == 0x6
	// Opmask (bit 5), ZMM_Hi256 (bit 6), Hi16_ZMM (bit 7) enabled by OS
	osAVX512 := osAVX && ((xcr0 & 0xE0) == 0xE0)

	_, ebx7, _, _ := cpuid(7, 0)
	if osAVX && (ebx7&(1<<5)) != 0 {
		HasAVX2 = true
	}
	// AVX-512F (EBX bit 16)
	if osAVX512 && (ebx7&(1<<16)) != 0 {
		HasAVX512F = true
	}
	// SHA-NI (EBX bit 29)
	if (ebx7 & (1 << 29)) != 0 {
		HasSHANI = true
	}
}

// DefaultBackend returns the fastest backend supported by this CPU.
func DefaultBackend() Backend {
	if HasAVX512F {
		return BackendAVX512
	}
	if HasAVX2 {
		return BackendAVX2
	}
	return BackendGeneric
}
