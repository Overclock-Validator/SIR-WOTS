//go:build !amd64

package sirwots

func VerifyXmss(w XmssWindowContext, treeRoot [16]byte, payloadHash [32]byte, sigBytes []byte) bool {
	return VerifyXmssGeneric(w, treeRoot, payloadHash, sigBytes)
}

func VerifyXmssWithBackend(_ Backend, w XmssWindowContext, treeRoot [16]byte, payloadHash [32]byte, sigBytes []byte) bool {
	return VerifyXmssGeneric(w, treeRoot, payloadHash, sigBytes)
}

func VerifyXmssBatch(items []XmssVerifyItem, results []bool) {
	VerifyXmssBatchGeneric(items, results)
}

func VerifyXmssBatchWithBackend(_ Backend, items []XmssVerifyItem, results []bool) {
	VerifyXmssBatchGeneric(items, results)
}
