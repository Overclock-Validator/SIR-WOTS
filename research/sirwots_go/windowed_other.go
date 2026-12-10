//go:build !amd64

package sirwots

type DW2VerifyItem struct {
	Mode          ChainMode
	NetworkID     uint32
	AccountID     [32]byte
	RecoveryEpoch uint32
	TreeRoot      [16]byte
	Auth          *DualWindowAuth
}

func VerifyDW2SigFast(
	_ Backend,
	mode ChainMode,
	networkID uint32,
	accountID [32]byte,
	recoveryEpoch uint32,
	treeRoot [16]byte,
	auth *DualWindowAuth,
) bool {
	return VerifyDW2Sig(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)
}

func VerifyDW2Batch(_ Backend, items []DW2VerifyItem, results []bool) {
	for i := range items {
		it := &items[i]
		results[i] = VerifyDW2Sig(it.Mode, it.NetworkID, it.AccountID, it.RecoveryEpoch, it.TreeRoot, it.Auth)
	}
}
