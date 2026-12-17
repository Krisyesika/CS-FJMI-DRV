"""Class-wise exact-k adapter used in the matched-k evaluation arm.

Version: minrank_equal_class_1.0 (exact_k_adapter in FINAL_PROTOCOL.json).
Merges class-specific rankings by minimum rank with equal class weight.
Original feature ordering is a deterministic final tie-break and not necessarily feature-order invariant.
"""
from __future__ import annotations
from collections import defaultdict
def validate_perclass(per):
    if not isinstance(per,dict) or not per:raise ValueError('Missing classwise ranking')
    ans={}
    for c,seq in per.items():
        if c=='global':raise ValueError('Only class-specific rankings accepted')
        cls=str(c);val=[int(v) for v in seq]
        if len(set(val))!=len(val):raise ValueError('Duplicate feature within a class')
        if any(x<0 for x in val):raise ValueError('Negative feature index')
        ans[cls]=val
    return ans


def minrank_equal_class_1_0(per,k):
    """Symmetric rank-aggregation proposal; does not re-fit feature selection."""
    if not isinstance(k,int) or k<1:raise ValueError('Invalid k')
    per=validate_perclass(per)
    ranks=defaultdict(list)
    for seq in per.values():
        for rank,feature in enumerate(seq):ranks[feature].append(rank)
    if len(ranks)<k:
        raise ValueError(f'Only {len(ranks)} unique classwise ranking candidates for k={k}')
    ranking=sorted(ranks,key=lambda feature:(min(ranks[feature]),-len(ranks[feature]),feature))
    return sorted(ranking[:k])


