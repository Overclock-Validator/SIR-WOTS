//go:build !amd64

package sirwots

// Verify verifies a single 498-byte SirWOTS-128 v1 authorization.
func Verify(ctx Context, pkRoot [16]byte, action Action, authBytes []byte) bool {
	return VerifyGeneric(ctx, pkRoot, action, authBytes)
}

// VerifyWithBackend verifies a single authorization using the portable backend on non-amd64.
func VerifyWithBackend(_ Backend, ctx Context, pkRoot [16]byte, action Action, authBytes []byte) bool {
	return VerifyGeneric(ctx, pkRoot, action, authBytes)
}

// VerifyBatch verifies a batch of distinct authorizations.
func VerifyBatch(items []VerifyItem, results []bool) {
	VerifyBatchGeneric(items, results)
}

// VerifyBatchWithBackend verifies a batch of distinct authorizations on non-amd64.
func VerifyBatchWithBackend(_ Backend, items []VerifyItem, results []bool) {
	VerifyBatchGeneric(items, results)
}
