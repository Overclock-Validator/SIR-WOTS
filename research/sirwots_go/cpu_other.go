//go:build !amd64

package sirwots

// Backend selects the verification implementation.
type Backend int

const (
	BackendAuto Backend = iota
	BackendGeneric
	BackendAVX2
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

var (
	HasAVX2    = false
	HasAVX512F = false
	HasSHANI   = false
)

// DefaultBackend returns BackendGeneric on non-amd64 platforms.
func DefaultBackend() Backend {
	return BackendGeneric
}
