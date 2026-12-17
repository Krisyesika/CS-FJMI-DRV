"""Baseline selector classes (CMIM, FH, FJMI, FJMI-IV, FJMI-UR, JMI, MIFS, MIM, mRMR).

The class definitions are taken unchanged from the original implementation notebooks
(file name and SHA-256 are given above each class) and are evaluated under the
harmonized protocol in FINAL_PROTOCOL.json.
"""
import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.preprocessing import KBinsDiscretizer, LabelEncoder
from sklearn.metrics import mutual_info_score
from scipy.spatial.distance import cdist


# Source: CMIM.ipynb (SHA-256 3f9b039ce73f23ce50bb5ef0fe2c3bee2754cc5069832c0fddada05a4f5080e9)
class CMIMFeatureSelector(BaseEstimator, TransformerMixin):
    """
    CMIM Implementation (Fast Version with Discretization).
    Selects the feature that maximises I(f; Y | Selected).
    """
    def __init__(self, ratio=0.5, n_bins=3, random_state=42):
        self.ratio = ratio
        self.n_bins = n_bins
        self.random_state = random_state
        self.selected_indices_ = []

    def _entropy(self, values):
        """Shannon entropy H(X)."""
        counts = np.bincount(values)
        probs = counts[counts > 0] / len(values)
        return -np.sum(probs * np.log2(probs))

    def _joint_entropy(self, x, y):
        """Joint entropy H(X, Y) using fast label encoding."""
        # Fast trick: build a single label from (x, y)
        # Assumes x and y are small (discretized) integers
        combined = x + (np.max(x) + 1) * y
        return self._entropy(combined)

    def _conditional_mi(self, f_cand, target, f_cond):
        """
        Computes I(f_cand; target | f_cond)
        Rumus: H(f_cand, f_cond) + H(target, f_cond) - H(f_cand, target, f_cond) - H(f_cond)
        """
        # H(f_cond)
        h_z = self._entropy(f_cond)
        # H(f_cand, f_cond)
        h_xz = self._joint_entropy(f_cand, f_cond)
        # H(target, f_cond)
        h_yz = self._joint_entropy(target, f_cond)
        
        # H(f_cand, target, f_cond): combine 3 variables
        combined_xy = f_cand + (np.max(f_cand) + 1) * target
        h_xyz = self._joint_entropy(combined_xy, f_cond)

        return h_xz + h_yz - h_xyz - h_z

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_keep = int(np.ceil(n_features * self.ratio))
        n_keep = max(1, n_keep)
        
        # 1. Discretize data (required for the speed of CMIM)
        # Simple binning keeps the entropy computation fast (O(N) instead of O(N^2))
        est = KBinsDiscretizer(n_bins=self.n_bins, encode='ordinal', strategy='uniform', subsample=None)
        try:
            X_disc = est.fit_transform(X).astype(int)
        except:
            # Fallback on failure (e.g. constant data)
            X_disc = X.astype(int)

        # Ensure y is integer-coded
        if not np.issubdtype(y.dtype, np.integer):
            y = LabelEncoder().fit_transform(y)

        # 2. Initialisation: MI(X; Y) for all features (initial MIM score)
        # The initial CMIM score is the standard MI
        scores = np.zeros(n_features)
        for i in range(n_features):
            scores[i] = mutual_info_score(X_disc[:, i], y)
            
        selected = []
        # Mask of features not yet selected
        current_mask = np.ones(n_features, dtype=bool) 
        
        # 3. Iterative Selection
        for _ in range(n_keep):
            # Find the best-scoring feature among those not yet selected
            valid_indices = np.where(current_mask)[0]
            if len(valid_indices) == 0: break
            
            best_idx_local = np.argmax(scores[valid_indices])
            best_feat = valid_indices[best_idx_local]
            
            selected.append(best_feat)
            current_mask[best_feat] = False
            
            # 4. Update the score of the remaining features (conditional update)
            # Score_j = min(Score_j, I(X_j; Y | X_newly_selected))
            # Optimization: Fleuret's Fast CMIM logic
            # Update the scores against the feature selected last (best_feat)
            
            f_sel_data = X_disc[:, best_feat]
            
            # Loop only over features not yet selected
            remaining_feats = np.where(current_mask)[0]
            
            for f_idx in remaining_feats:
                # Conditional MI given the feature that was just added
                cond_mi = self._conditional_mi(X_disc[:, f_idx], y, f_sel_data)
                
                # CMIM criterion: minimum of (old score, new conditional MI)
                # That is, the information of a feature is limited by the most similar feature in the selected set
                scores[f_idx] = min(scores[f_idx], cond_mi)

        self.selected_indices_ = np.array(selected)
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


# Source: FH.ipynb (SHA-256 0f939584d70dfaac0eb581fc2741dd82753bf72287e3164d3999b038e7c5a9ed)
class FHFeatureSelector(BaseEstimator, TransformerMixin):
    """
    FH (Fuzzy Entropy) Feature Selection - Luukka's Original Logic.
    
    Logic:
    1. Calculate Ideal Vectors (Generalized Mean) for each class.
    2. Calculate Similarity of ALL samples to ALL Ideal Vectors.
    3. Calculate Entropy of these similarities.
    4. Remove features with HIGHEST entropy (Keep LOWEST).
    """
    def __init__(self, ratio=0.5, p=1.0, measure='luca', random_state=42):
        self.ratio = ratio
        self.p = p
        self.measure = measure
        self.random_state = random_state
        self.selected_indices_ = []

    def fit(self, X, y):
        # X is already scaled to [0, 1] by the pipeline, as required by FH.
        n_samples, n_features = X.shape
        n_keep = int(np.ceil(n_features * self.ratio))
        n_keep = max(1, n_keep)
        
        classes = np.unique(y)
        n_classes = len(classes)
        
        # 1. Calculate Ideal Vectors (Arithmetic Mean, p=1 default)
        # As in the reference implementation: idealvec_s[k, :] = data[idx].iloc[:, :-1].mean(axis=0)
        ideals = np.zeros((n_classes, n_features))
        for i, c in enumerate(classes):
            X_c = X[y == c]
            ideals[i, :] = np.mean(X_c, axis=0) # Assumes m=1 (arithmetic mean), the default of the reference implementation
            
        # 2. Calculate Entropy per Feature (Vectorized for Speed)
        # The reference implementation uses 3 loops (samples, features, classes).
        # They are vectorised here for speed in Python.
        
        entropies = np.zeros(n_features)
        delta = 1e-10 # As in the reference implementation
        
        # Pre-compute powers if p != 1
        if self.p != 1.0:
            X_pow = X ** self.p
            ideals_pow = ideals ** self.p
        else:
            X_pow = X
            ideals_pow = ideals

        for f in range(n_features):
            # Column of feature f for all samples (shape: N_samples x 1)
            x_col = X_pow[:, f].reshape(-1, 1)
            
            # Ideal value of feature f for all classes (shape: 1 x N_classes)
            v_row = ideals_pow[:, f].reshape(1, -1)
            
            # Broadcasting: differences between all samples and all ideal vectors at once
            # Result Shape: (N_samples, N_classes)
            # Formula in the paper: (1 - |v^p - x|^p)^(1/p)
            # Reference implementation: (1 - abs(ideal**p - data)**p)**(1/p).
            # The general form of Eq. (5) is followed: 1 - |x^p - v^p| for p=1.
            
            diff = np.abs(v_row - x_col) # |v^p - x^p| when p has already been applied
            
            if self.p == 1.0:
                sim = 1.0 - diff
            else:
                # Correction following Eq. (5), generalized Lukasiewicz
                sim = (1.0 - diff) ** (1.0/self.p) 
            
            # Clip for numerical safety
            sim = np.clip(sim, 0.0, 1.0)
            
            # Flatten the similarity matrix of this feature (m * l values)
            sim_flat = sim.flatten()
            
            # 3. Calculate Entropy (Measure)
            if self.measure == 'luca':
                # De Luca & Termini
                # Handle log(0)
                sim_flat[sim_flat == 1] = 1 - delta
                sim_flat[sim_flat == 0] = delta
                
                H = -sim_flat * np.log(sim_flat) - (1 - sim_flat) * np.log(1 - sim_flat)
                
            elif self.measure == 'park':
                # Parkash et al.
                H = np.sin(np.pi / 2 * sim_flat) + np.sin(np.pi / 2 * (1 - sim_flat)) - 1
            
            # Sum entropy for this feature
            entropies[f] = np.sum(H)

        # 4. Select Features
        # Reference implementation: "Find maximum feature... Removing feature"
        # The feature with the highest entropy is the worst feature.
        # The best features (lowest entropy) are kept.
        
        # Sort ascending and take the first n_keep
        self.selected_indices_ = np.argsort(entropies)[:n_keep]
        
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


# Source: FJMI.ipynb (SHA-256 a930e047e7ae52afedcc20e69b3517a525985ab27749b88b31678a3d26a25ce5)
class FJMIFeatureSelector(BaseEstimator, TransformerMixin):
    """
    FJMI (Fuzzy Joint Mutual Information) Implementation.
    Reference: Salem et al., "Feature selection and threshold method based on fuzzy joint mutual information" (2021).
    
    Key Features:
    1. Auto-Threshold: Stops when I(NewFeature, FRM; C) <= Previous Score.
    2. No Subsampling: Uses full N x N matrices to demonstrate true time complexity.
    """
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.selected_indices_ = []

    # Helper Functions (Vectorized)
    
    def _relation(self, x):
        """
        Eq (15): E_f(xi, xj) = exp(-|xi - xj|)
        """
        # x shape: (n_samples,)
        # Output: (n_samples, n_samples)
        # Note: This is O(N^2) memory. For N=11500, this is ~1GB RAM per feature.
        diff = np.abs(x[:, None] - x[None, :])
        return np.exp(-diff)

    def _decision(self, y):
        """Eq (16): Crisp relation for class."""
        return (y[:, None] == y[None, :]).astype(float)

    def _fuzzy_entropy(self, rel_matrix):
        """Eq (5): H(f) calculation."""
        n = rel_matrix.shape[0]
        cardinalities = np.sum(rel_matrix, axis=1)
        probs = cardinalities / n
        probs = np.clip(probs, 1e-12, 1.0)
        return -np.mean(np.log2(probs))

    def _F_MI(self, relx, rely):
        """Eq (8): I(X; Y)"""
        Hx = self._fuzzy_entropy(relx)
        Hy = self._fuzzy_entropy(rely)
        relxy = np.minimum(relx, rely)
        Hxy = self._fuzzy_entropy(relxy)
        return Hx + Hy - Hxy

    def _Joint_MI(self, rel_f, FRM, rel_C):
        """
        Calculate Joint MI: I(E_f, FRM; E_C)
        Using Eq (17) concept.
        The paper implies: Joint Relation of (f, FRM) is intersection (min).
        So I(A, B; C) = I(Min(A, B); C) based on their logic of Indiscernibility.
        """
        # Indiscernibility of f and FRM (Intersection)
        rel_joint_features = np.minimum(rel_f, FRM)
        
        # Calculate MI between (f AND FRM) and Class
        # I(Joint; C) = H(Joint) + H(C) - H(Joint, C)
        return self._F_MI(rel_joint_features, rel_C)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # PHASE 1: Initialization (Algorithm 1 Lines 1-5)
        RS = [] # RS <- Empty
        FRM = None # FRM <- Empty
        current_score = 0.0
        previous_score = 0.0
        
        # Available features mask
        available_features = np.ones(n_features, dtype=bool)
        
        # Precompute Class Relation (relc)
        rel_C = self._decision(y)
        
        # PHASE 2: Select First Feature (Algorithm 1 Lines 6-12)
        # "Select feature with max I(f; C)"
        
        candidates_score = np.zeros(n_features)
        
        # Note: Calculating relation matrix for ALL features at once might kill RAM.
        # We calculate on demand inside loop.
        for i in range(n_features):
            rel_f = self._relation(X[:, i])
            candidates_score[i] = self._F_MI(rel_f, rel_C)
            
        best_first_idx = np.argmax(candidates_score)
        max_first_score = candidates_score[best_first_idx]
        
        # Update State
        RS.append(best_first_idx)
        available_features[best_first_idx] = False
        
        # FRM <- M(f_i)
        FRM = self._relation(X[:, best_first_idx])
        
        # current <- score
        current_score = max_first_score
        
        # PHASE 3: Select Best Feature Subset (Algorithm 1 Lines 13-22)
        # "while current > previous do"
        
        while current_score > previous_score:
            previous_score = current_score
            
            best_new_score = -np.inf
            best_new_idx = -1
            
            # Identify candidates
            candidate_indices = np.where(available_features)[0]
            if len(candidate_indices) == 0:
                break
            
            # Loop candidates (Line 15)
            for f_i in candidate_indices:
                rel_f = self._relation(X[:, f_i])
                
                # Calculate I(E_f, FRM; E_C) (Line 16)
                # Note: The paper calls this Joint MI.
                # In Algorithm 1 line 16: candidate[] <- I(E_f, FRM; E_C)
                j_score = self._Joint_MI(rel_f, FRM, rel_C)
                
                if j_score > best_new_score:
                    best_new_score = j_score
                    best_new_idx = f_i
            
            # Check stopping condition implicitly via the loop check next time
            # Algorithm 1 Line 17: Select max
            # Line 18: RS <- RS U {f_i} (It adds it regardless, then checks condition next loop)
            # Line 22: current <- score
            
            # Implementation note: if best_new_score <= previous_score,
            # the original algorithm still adds that feature and updates current,
            # and the 'while' loop stops at the NEXT iteration.
            # So the last feature, which makes the score drop, is still selected.
            
            if best_new_idx != -1:
                RS.append(best_new_idx)
                available_features[best_new_idx] = False
                
                # Update FRM (Line 20-21)
                # P = {FRM, M(f_i)} -> FRM = M(ind(P)) = min(FRM, M(f_i))
                rel_best = self._relation(X[:, best_new_idx])
                FRM = np.minimum(FRM, rel_best)
                
                # Update current (Line 22)
                current_score = best_new_score
            else:
                break

        self.selected_indices_ = np.array(RS)
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


# Source: FJMIIV.ipynb (SHA-256 65c4f562cfc72fb71c5e15f6b7dcc150dc2e07598116c417f08fb4d43ecc1dc9)
class FJMIIVFeatureSelector(BaseEstimator, TransformerMixin):
    """
    FJMIIV Implementation - STRICT REPLICATION.
    Includes internal normdata logic (Class-dependent ideal vector construction).
    """
    def __init__(self, measure='luca', p=1, random_state=42):
        self.measure = measure
        self.p = p
        self.random_state = random_state
        self.selected_indices_ = []

    def _normdata_logic(self, X, y):
        """
        Replicates 'normdata' logic: Shift -> Ideal -> Normalize.
        """
        m, t = X.shape
        classes = np.unique(y) 
        l = len(classes)
        
        # 1. Shift Data
        mins_v = np.min(X, axis=0)
        shift = np.abs(mins_v)
        X_shifted = X + shift
        
        # 2. Calculate Ideal Vectors from SHIFTED Data
        idealvec_s = np.zeros((l, t))
        for k_idx, k in enumerate(classes):
            mask = (y == k)
            if np.sum(mask) > 0:
                idealvec_s[k_idx, :] = np.mean(X_shifted[mask], axis=0)
        
        # 3. Normalize by Max of SHIFTED Data
        maxs_v = np.max(X_shifted, axis=0)
        maxs_v[maxs_v == 0] = 1.0 # Safety
        
        X_norm = X_shifted / maxs_v
        ideal_norm = idealvec_s / maxs_v
        
        return X_norm, ideal_norm

    def _simRelation_logic(self, X, y):
        X_norm, ideal_vecs = self._normdata_logic(X, y)
        
        m, t = X_norm.shape
        l = ideal_vecs.shape[0]
        
        X_exp = X_norm[:, np.newaxis, :]
        Ideal_exp = ideal_vecs[np.newaxis, :, :]
        
        diff = np.abs(Ideal_exp**self.p - X_exp**self.p)
        sim_3d = (1 - diff**self.p)**(1/self.p)
        
        sim_tml = sim_3d.transpose(2, 0, 1)
        sim_reshaped = sim_tml.reshape(t, m * l, order='F')
        return sim_reshaped.T

    def _FH(self, sim):
        if self.measure == 'luca':
            delta = 1e-10
            s = np.clip(sim, delta, 1 - delta)
            H = np.sum(-s * np.log(s) - (1 - s) * np.log(1 - s))
        elif self.measure == 'park':
            H = np.sum(np.sin(np.pi / 2 * sim) + np.sin(np.pi / 2 * (1 - sim)) - 1)
        return H

    def _FFMI2(self, f1, f2, HC):
        H1 = self._FH(f1)
        f12 = np.minimum(f1, f2)
        H12 = self._FH(f12)
        if self.measure == 'luca': return H1 + HC - H12
        elif self.measure == 'park':
            H2 = self._FH(f2)
            return H1 + H2 - H12

    def _FMI3(self, f1, f2, f3, HC, ICX):
        f12 = np.minimum(f1, f2)
        f123 = np.minimum(f12, f3)
        if self.measure == 'luca':
            H2 = self._FH(f2)
            f23 = np.minimum(f2, f3)
            H23 = self._FH(f23)
            H12 = self._FH(f12) 
            H123 = self._FH(f123)
            return (ICX + H2 + H123) - (H12 + H23)
        elif self.measure == 'park':
            H1 = self._FH(f1); H2 = self._FH(f2); H3 = self._FH(f3)
            H12 = self._FH(f12); f13 = np.minimum(f1, f3); H13 = self._FH(f13)
            f23 = np.minimum(f2, f3); H23 = self._FH(f23); H123 = self._FH(f123)
            return (H1 + H2 + H3 + H123) - (H12 + H23 + H13)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        y_encoded = LabelEncoder().fit_transform(y)
        y_1based = y_encoded + 1
        
        sim = self._simRelation_logic(X, y_1based)
        
        y_col = y_1based.reshape(-1, 1)
        relc_matrix = self._simRelation_logic(y_col, y_1based)
        relc = relc_matrix[:, 0]
        
        HC = self._FH(relc)
        
        I_Cx = np.zeros(n_features)
        max_mi = -np.inf
        first_feature = -1
        
        for i in range(n_features):
            I_Cx[i] = self._FFMI2(sim[:, i], relc, HC)
            if I_Cx[i] > max_mi:
                max_mi = I_Cx[i]; first_feature = i
                
        best_fs = [first_feature]
        best_vals = [max_mi]
        SN = sim[:, first_feature]
        selected_mask = np.zeros(n_features, dtype=bool)
        selected_mask[first_feature] = True
        
        for n in range(2, n_features + 1):
            max_IcSNx = -np.inf
            best_feature_next = -1
            candidates = np.where(~selected_mask)[0]
            if len(candidates) == 0: break
            
            I_CSN = self._FFMI2(SN, relc, HC)
            
            for i in candidates:
                relxn = sim[:, i]
                I_SNxc = self._FMI3(relxn, SN, relc, HC, I_Cx[i])
                JRes = I_Cx[i] + I_CSN - I_SNxc
                if JRes > max_IcSNx:
                    max_IcSNx = JRes; best_feature_next = i
            
            if max_IcSNx <= best_vals[-1]: break
            best_fs.append(best_feature_next)
            best_vals.append(max_IcSNx)
            SN = np.minimum(SN, sim[:, best_feature_next])
            selected_mask[best_feature_next] = True
            
        self.selected_indices_ = np.array(best_fs)
        return self

    def transform(self, X):
        return X[:, self.selected_indices_] if len(self.selected_indices_) > 0 else np.empty((X.shape[0], 0))


# Source: FJMIUR.ipynb (SHA-256 eca2432626c498ba57df95104edea5e147c9a3058dfef6ddae63ca72190cce28)
class FJMIURFeatureSelector(BaseEstimator, TransformerMixin):
    """
    FJMIUR Implementation based on Author's Snippet & Paper.
    Phase 1: ISUR (Instance Selection) to reduce samples to uncertainty region.
    Phase 2: FJMI with Auto-Threshold on the reduced dataset.
    """
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.selected_indices_ = []
        self.selected_instance_count_ = 0

    # ISUR Helper Functions
    def _distfunc(self, X, Y):
        """
        Calculates distance and selects indices in Y closest to X.
        Equivalent to: sel_indx = distfunc(mindata, maxdata)
        """
        # cdist computes distance between each pair of the two collections of inputs.
        # D shape: (len(X), len(Y))
        D = cdist(X, Y, metric='euclidean')
        # For each x in X (minority), find index of closest y in Y (majority)
        selected = np.argmin(D, axis=1)
        return selected

    def _ISUR(self, X, y):
        """
        Instance Selection based on Uncertainty Region.
        Logic: Keep all minority samples. Select nearest majority samples.
        """
        classes = np.unique(y)
        if len(classes) < 2:
            return X, y # Cannot select if only 1 class

        # Identify minority class
        class_counts = [np.sum(y == c) for c in classes]
        min_cls_idx = np.argmin(class_counts)
        min_cls_label = classes[min_cls_idx]

        # Split data
        mask_min = (y == min_cls_label)
        X_min = X[mask_min]
        y_min = y[mask_min]
        
        mask_max = ~mask_min
        X_max = X[mask_max]
        y_max = y[mask_max]

        if len(X_max) == 0: return X, y

        # Select majority instances closest to minority instances
        # "sel_indx = distfunc(mindata[:, :-1], maxdata[:, :-1])"
        sel_indices = self._distfunc(X_min, X_max)
        
        X_max_sel = X_max[sel_indices]
        y_max_sel = y_max[sel_indices]

        # Combine
        X_new = np.vstack((X_min, X_max_sel))
        y_new = np.hstack((y_min, y_max_sel))
        
        return X_new, y_new

    # FJMI Helper Functions (Same as FJMI)
    def _relation(self, x):
        diff = np.abs(x[:, None] - x[None, :])
        return np.exp(-diff)

    def _decision(self, y):
        return (y[:, None] == y[None, :]).astype(float)

    def _fuzzy_entropy(self, rel_matrix):
        n = rel_matrix.shape[0]
        cardinalities = np.sum(rel_matrix, axis=1)
        probs = cardinalities / n
        probs = np.clip(probs, 1e-12, 1.0)
        return -np.mean(np.log2(probs))

    def _F_MI(self, relx, rely):
        Hx = self._fuzzy_entropy(relx)
        Hy = self._fuzzy_entropy(rely)
        relxy = np.minimum(relx, rely)
        Hxy = self._fuzzy_entropy(relxy)
        return Hx + Hy - Hxy

    def _iF_MI(self, relx, rely, relz):
        # I(f; SN; C) -> Interaction Information
        Hx = self._fuzzy_entropy(relx)
        Hy = self._fuzzy_entropy(rely)
        Hz = self._fuzzy_entropy(relz)
        
        relxy = np.minimum(relx, rely)
        Hxy = self._fuzzy_entropy(relxy)
        
        relxz = np.minimum(relx, relz)
        Hxz = self._fuzzy_entropy(relxz)
        
        relyz = np.minimum(rely, relz)
        Hyz = self._fuzzy_entropy(relyz)
        
        relxyz = np.minimum(np.minimum(relx, rely), relz)
        Hxyz = self._fuzzy_entropy(relxyz)
        
        return (Hx + Hy + Hz + Hxyz) - (Hxy + Hxz + Hyz)

    def fit(self, X, y):
        # 1. Apply ISUR to reduce instances
        X_reduced, y_reduced = self._ISUR(X, y)
        self.selected_instance_count_ = X_reduced.shape[0]
        
        # 2. Apply FJMI on reduced data
        self._fjmi_logic(X_reduced, y_reduced)
        return self

    def _fjmi_logic(self, X, y):
        n_features = X.shape[1]
        
        # Initialization
        RS = []
        FRM = None # SN in snippet
        current_val = 0.0
        best_vals = []
        
        # Mask for available features
        available = np.ones(n_features, dtype=bool)
        
        # Precompute Class Relation
        rel_C = self._decision(y)
        
        # --- First Feature Selection (Max I(f; C)) ---
        max_mi = -np.inf
        first_feature = -1
        
        # Loop all features to find first
        for i in range(n_features):
            rel_f = self._relation(X[:, i])
            i_cx = self._F_MI(rel_f, rel_C)
            if i_cx > max_mi:
                max_mi = i_cx
                first_feature = i
        
        if first_feature == -1: # Should not happen unless empty
            return

        RS.append(first_feature)
        best_vals.append(max_mi)
        available[first_feature] = False
        
        # Initialize SN (FRM)
        FRM = self._relation(X[:, first_feature])
        
        # --- Forward Selection Loop (Auto Threshold) ---
        # "for n in range(1, data.shape[1] - 1)"
        for _ in range(1, n_features):
            max_IcSNx = -np.inf # Max Gain
            best_feature_next = -1
            
            candidates = np.where(available)[0]
            if len(candidates) == 0: break
            
            # Constant for this iter: I(SN; C)
            I_CSN = self._F_MI(FRM, rel_C)
            
            for i in candidates:
                rel_f = self._relation(X[:, i])
                
                # I(f; SN; C) -> Interaction
                I_SNxc = self._iF_MI(rel_f, FRM, rel_C)
                
                # I(f; C)
                I_Cx = self._F_MI(rel_f, rel_C)
                
                # JRes = I(f;C) + I(SN;C) - I(f;SN;C)
                JRes = I_Cx + I_CSN - I_SNxc
                
                if JRes > max_IcSNx:
                    max_IcSNx = JRes
                    best_feature_next = i
            
            # --- Auto-Threshold Stopping Condition ---
            # "if max_IcSNx <= best_val[-1]: break"
            if max_IcSNx <= best_vals[-1]:
                break
                
            # Update State
            RS.append(best_feature_next)
            best_vals.append(max_IcSNx)
            available[best_feature_next] = False
            
            # Update SN: "SN = np.minimum(SN, relation(data[:, bestFeature]))"
            rel_next = self._relation(X[:, best_feature_next])
            FRM = np.minimum(FRM, rel_next)
            
        self.selected_indices_ = np.array(RS)

    def transform(self, X):
        return X[:, self.selected_indices_]


# Source: JMI.ipynb (SHA-256 68d56115a9513c25af7401750b3f2efdc16771fdd3da0ddad56a0acdad1fd8cf)
class JMIFeatureSelector(BaseEstimator, TransformerMixin):
    """
    JMI Implementation (Fast Version with Discretization).
    Score(f) = Sum_{s in Selected} I(f, s; Y)
    """
    def __init__(self, ratio=0.5, n_bins=3, random_state=42):
        self.ratio = ratio
        self.n_bins = n_bins
        self.random_state = random_state
        self.selected_indices_ = []

    def _entropy(self, values):
        """Shannon entropy H(X)."""
        counts = np.bincount(values)
        probs = counts[counts > 0] / len(values)
        return -np.sum(probs * np.log2(probs))

    def _joint_entropy_2(self, x, y):
        """Joint entropy H(X, Y) with integer packing."""
        # x + (max_x + 1) * y
        combined = x + (np.max(x) + 1) * y
        return self._entropy(combined)

    def _joint_entropy_3(self, x, z, y):
        """Joint entropy H(X, Z, Y) with integer packing."""
        mult1 = np.max(x) + 1
        mult2 = mult1 * (np.max(z) + 1)
        combined = x + mult1 * z + mult2 * y
        return self._entropy(combined)

    def _calculate_joint_mutual_info(self, f_cand, f_sel, y, h_y):
        """
        Computes I(f_cand, f_sel; Y)
        Rumus: H(f_cand, f_sel) + H(Y) - H(f_cand, f_sel, Y)
        """
        h_xz = self._joint_entropy_2(f_cand, f_sel)
        h_xzy = self._joint_entropy_3(f_cand, f_sel, y)
        return h_xz + h_y - h_xzy

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_keep = int(np.ceil(n_features * self.ratio))
        n_keep = max(1, n_keep)
        
        # 1. Discretize data (same as CMIM, required for speed)
        est = KBinsDiscretizer(n_bins=self.n_bins, encode='ordinal', strategy='uniform', subsample=None)
        try:
            X_disc = est.fit_transform(X).astype(int)
        except:
            X_disc = X.astype(int)

        # Ensure y is integer-coded
        if not np.issubdtype(y.dtype, np.integer):
            y = LabelEncoder().fit_transform(y)
            
        # Precompute H(Y)
        h_y = self._entropy(y)

        # 2. Initialisation: select the first feature by MI(X; Y)
        mi_scores = np.zeros(n_features)
        for i in range(n_features):
            mi_scores[i] = mutual_info_score(X_disc[:, i], y)
            
        selected = []
        mask = np.ones(n_features, dtype=bool) 
        
        # First feature: maximum MI
        best_idx = np.argmax(mi_scores)
        selected.append(best_idx)
        mask[best_idx] = False
        
        # Array that accumulates the JMI score
        # JMI(X_k) = Sum_{j in S} I(X_k, X_j; Y)
        # It starts empty because JMI is a sum over pairs.
        # When the first feature is selected, I(X_k, X_first; Y) is added to the score.
        jmi_scores = np.zeros(n_features)

        # 3. Iterative Selection (Incremental Update)
        for _ in range(n_keep - 1):
            valid_indices = np.where(mask)[0]
            if len(valid_indices) == 0: break
            
            # Feature selected last
            last_selected_feat = X_disc[:, selected[-1]]
            
            # The JMI score is updated by adding only the new term: I(X_cand, X_new; Y)
            for idx in valid_indices:
                cand_data = X_disc[:, idx]
                joint_mi_term = self._calculate_joint_mutual_info(cand_data, last_selected_feat, y, h_y)
                jmi_scores[idx] += joint_mi_term
            
            # Select the feature with the highest total JMI score
            best_idx_local = np.argmax(jmi_scores[valid_indices])
            best_feat = valid_indices[best_idx_local]
            
            selected.append(best_feat)
            mask[best_feat] = False

        self.selected_indices_ = np.array(selected)
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


# Source: MIFS.ipynb (SHA-256 318063c97b22be5beeb0fca28d0714ee90a4f1bae4aafa54c1fa3475b28f17cb)
class MIFSFeatureSelector(BaseEstimator, TransformerMixin):
    """
    MIFS (Mutual Information Feature Selection) Implementation.
    Criterion: Maximize [ I(f;y) - beta * Sum(I(f;s)) ]
    Reference: Battiti, R. (1994). Using mutual information for selecting features...
    """
    def __init__(self, ratio=0.5, n_bins=3, beta=0.5, random_state=42):
        self.ratio = ratio
        self.n_bins = n_bins
        self.beta = beta
        self.random_state = random_state
        self.selected_indices_ = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_keep = int(np.ceil(n_features * self.ratio))
        n_keep = max(1, n_keep)
        
        # 1. Discretize data (required for the speed of the entropy/MI computation)
        est = KBinsDiscretizer(n_bins=self.n_bins, encode='ordinal', strategy='uniform', subsample=None)
        try:
            X_disc = est.fit_transform(X).astype(int)
        except:
            X_disc = X.astype(int)

        # Ensure y is integer-coded
        if not np.issubdtype(y.dtype, np.integer):
            y = LabelEncoder().fit_transform(y)
            
        # 2. Relevance I(X_i; Y) for all features
        relevance = np.zeros(n_features)
        for i in range(n_features):
            relevance[i] = mutual_info_score(X_disc[:, i], y)
            
        selected = []
        mask = np.ones(n_features, dtype=bool) 
        
        # First feature: the one with the highest relevance (max I(X;Y))
        best_idx = np.argmax(relevance)
        selected.append(best_idx)
        mask[best_idx] = False
        
        # Array that accumulates redundancy
        # Redundancy(f) = Sum_{s in S} I(f; s)
        redundancy_accum = np.zeros(n_features)

        # 3. Iterative Selection
        for _ in range(n_keep - 1):
            valid_indices = np.where(mask)[0]
            if len(valid_indices) == 0: break
            
            # Feature selected last
            last_selected_feat = X_disc[:, selected[-1]]
            
            # Update redundancy: add I(f_cand; last_selected) to the accumulator
            for idx in valid_indices:
                cand_data = X_disc[:, idx]
                # MI between the candidate and the feature selected last
                mi_vals = mutual_info_score(cand_data, last_selected_feat)
                redundancy_accum[idx] += mi_vals
            
            # MIFS score
            # Score = Relevance - beta * Sum(Redundancy)
            # Unlike mRMR, MIFS does NOT divide by |S|
            
            mifs_scores = relevance[valid_indices] - (self.beta * redundancy_accum[valid_indices])
            
            # Select the feature with the highest MIFS score
            best_idx_local = np.argmax(mifs_scores)
            best_feat = valid_indices[best_idx_local]
            
            selected.append(best_feat)
            mask[best_feat] = False

        self.selected_indices_ = np.array(selected)
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


# Source: MIM.ipynb (SHA-256 26556d706865868f9c590f2e0b9af21a3cc9008424ffffd6149a0979541bdc42)
class MIMFeatureSelector(BaseEstimator, TransformerMixin):
    """
    MIM (Mutual Information Maximization) - Discrete MI version.
    Procedure:
      1) Discretize continuous features into n_bins (uniform-width).
      2) Rank features by I(X_i; Y) using mutual_info_score.
      3) Keep top ratio features (fixed budget).
    """
    def __init__(self, ratio=0.5, n_bins=3, random_state=42):
        self.ratio = ratio
        self.n_bins = n_bins
        self.random_state = random_state
        self.selected_indices_ = np.array([], dtype=int)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_keep = max(1, int(np.ceil(n_features * self.ratio)))

        # Discretize X (fit on training split inside CV/pipeline)
        est = KBinsDiscretizer(
            n_bins=self.n_bins, encode="ordinal", strategy="uniform", subsample=None
        )
        try:
            X_disc = est.fit_transform(X).astype(int)
        except Exception:
            X_disc = X.astype(int)

        # Ensure y is integer-coded
        if not np.issubdtype(y.dtype, np.integer):
            y = LabelEncoder().fit_transform(y)

        mi = np.zeros(n_features, dtype=float)
        for i in range(n_features):
            mi[i] = mutual_info_score(X_disc[:, i], y)

        self.selected_indices_ = np.argsort(mi)[::-1][:n_keep]
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


# Source: mRMR.ipynb (SHA-256 8aaea2aefd94f7ee9023a03a1c5fbac6f95ad22c6fae592f06b77bc0f0f65b00)
class MRMRFeatureSelector(BaseEstimator, TransformerMixin):
    """
    mRMR (Minimum Redundancy Maximum Relevance) Implementation.
    Criterion: Maximize [ I(f;y) - (1/|S|) * Sum(I(f;s)) ]
    """
    def __init__(self, ratio=0.5, n_bins=3, random_state=42):
        self.ratio = ratio
        self.n_bins = n_bins
        self.random_state = random_state
        self.selected_indices_ = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_keep = int(np.ceil(n_features * self.ratio))
        n_keep = max(1, n_keep)
        
        # 1. Discretize data (required for the speed of the entropy/MI computation)
        # Same binning as CMIM/JMI for a like-for-like comparison
        est = KBinsDiscretizer(n_bins=self.n_bins, encode='ordinal', strategy='uniform', subsample=None)
        try:
            X_disc = est.fit_transform(X).astype(int)
        except:
            X_disc = X.astype(int)

        # Ensure y is integer-coded
        if not np.issubdtype(y.dtype, np.integer):
            y = LabelEncoder().fit_transform(y)
            
        # 2. Relevance I(X_i; Y) for all features
        relevance = np.zeros(n_features)
        for i in range(n_features):
            relevance[i] = mutual_info_score(X_disc[:, i], y)
            
        selected = []
        mask = np.ones(n_features, dtype=bool) 
        
        # First feature: the one with the highest relevance (max I(X;Y))
        # The redundancy term is still 0 while S is empty.
        best_idx = np.argmax(relevance)
        selected.append(best_idx)
        mask[best_idx] = False
        
        # Array that accumulates redundancy
        # Redundancy(f) = Sum_{s in S} I(f; s)
        redundancy_accum = np.zeros(n_features)

        # 3. Iterative Selection
        for _ in range(n_keep - 1):
            valid_indices = np.where(mask)[0]
            if len(valid_indices) == 0: break
            
            # Feature selected last
            last_selected_feat = X_disc[:, selected[-1]]
            
            # Update redundancy: add I(f_cand; last_selected)
            for idx in valid_indices:
                cand_data = X_disc[:, idx]
                # MI between the candidate and the feature selected last
                mi_vals = mutual_info_score(cand_data, last_selected_feat)
                redundancy_accum[idx] += mi_vals
            
            # mRMR score
            # Score = Relevance - (Redundancy_Accum / |S|)
            n_selected = len(selected)
            
            # The score is computed only for valid candidates
            current_redundancy_avg = redundancy_accum[valid_indices] / n_selected
            mrmr_scores = relevance[valid_indices] - current_redundancy_avg
            
            # Select the feature with the highest mRMR score
            best_idx_local = np.argmax(mrmr_scores)
            best_feat = valid_indices[best_idx_local]
            
            selected.append(best_feat)
            mask[best_feat] = False

        self.selected_indices_ = np.array(selected)
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]

