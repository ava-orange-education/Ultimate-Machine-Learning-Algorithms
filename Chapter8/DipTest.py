from diptest import diptest

def perform_dip_test(X):
    """Perform Hartigan's dip test for unimodality."""
    # For multivariate data, apply to pairwise distances
    if X.ndim > 1 and X.shape[1] > 1:
        distances = pdist(X)
        dip, pval = diptest(distances)
    else:
        dip, pval = diptest(X.ravel())
        
    print(f"Dip statistic: {dip:.4f}, p-value: {pval:.4f}")
    print(f"Interpretation: {'Multimodal' if pval < 0.05 else 'Unimodal'} distribution likely")
    
    return dip, pval
perform_dip_test(X_uniform)

