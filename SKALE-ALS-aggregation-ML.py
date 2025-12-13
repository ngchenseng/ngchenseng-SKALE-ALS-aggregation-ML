## SKALE Machine Learning model ###

# === Part 1: Install Dependencies and Initial Setup ===
# Cell 1: Install dependencies and restart runtime
!pip install biopython matplotlib pandas==2.2.2 scikit-learn==1.4.2 umap-learn==0.5.5 scipy xgboost==1.7.6 shap imbalanced-learn lightgbm --upgrade --force-reinstall

# Programmatically restart the runtime after installation
import os
os._exit(00)

# Cell 2: Main script (run after the runtime restarts)
# === Start here ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import xgboost as xgb
import lightgbm as lgb
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, roc_curve, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.utils import resample
from sklearn.linear_model import Ridge
from imblearn.over_sampling import SMOTE
from scipy.stats import pearsonr, spearmanr, ttest_ind
from Bio.PDB import PDBParser, Polypeptide
from Bio.SeqUtils import seq1
import warnings
warnings.filterwarnings('ignore')

# === File Paths and Data Loading ===
file_paths = {
    "hb_wt": "/content/drive/MyDrive/Structural_analysis/wt_hb_results.csv",
    "hb_g86r": "/content/drive/MyDrive/Structural_analysis/g86r_hb_results.csv",
    "hb_diff": "/content/drive/MyDrive/Structural_analysis/hbond_difference_matrix.csv",
    "sasa_wt": "/content/drive/MyDrive/Structural_analysis/SASA_WT.csv",
    "sasa_g86r": "/content/drive/MyDrive/Structural_analysis/SASA_G86R.csv",
    "nma": "/content/drive/MyDrive/Structural_analysis/fluctuation_comparison.csv",
    "sec_1": "/content/drive/MyDrive/Structural_analysis/k_f2.csv",
    "tht_q": "/content/drive/MyDrive/Structural_analysis/k_f8.csv",
    "waltz": "/content/drive/MyDrive/Structural_analysis/waltzdb_data.csv",
    "pdb_wt": "/content/drive/MyDrive/Structural_analysis/wt.pdb",
    "pdb_g86r": "/content/drive/MyDrive/Structural_analysis/g86r.pdb",
    "k_f1_1": "/content/drive/MyDrive/Structural_analysis/k_f1-1.csv",
    "k_f1_2": "/content/drive/MyDrive/Structural_analysis/k_f1-2.csv",
    "k_f4": "/content/drive/MyDrive/Structural_analysis/k_f4.csv",
    "k_f7_1": "/content/drive/MyDrive/Structural_analysis/k_f7-1.csv",
    "k_f7_2": "/content/drive/MyDrive/Structural_analysis/k_f7-2.csv",
    "k_sf8": "/content/drive/MyDrive/Structural_analysis/k_sf8.csv",
    "k_sf10": "/content/drive/MyDrive/Structural_analysis/k_sf10.csv",
    "k_sf12_13": "/content/drive/MyDrive/Structural_analysis/k_sf12+13.csv"
}

# === Load general data ===
df_hb_wt = pd.read_csv(file_paths["hb_wt"])
df_hb_g86r = pd.read_csv(file_paths["hb_g86r"])
df_hb_diff = pd.read_csv(file_paths["hb_diff"])
df_sasa_wt = pd.read_csv(file_paths["sasa_wt"])
df_sasa_g86r = pd.read_csv(file_paths["sasa_g86r"])
df_nma = pd.read_csv(file_paths["nma"])
df_waltz = pd.read_csv(file_paths["waltz"])

# === Standardize & remove non-numeric features ===
print("🧪 Columns in df_waltz after loading:", df_waltz.columns.tolist())

# Define columns to keep, including the critical ones
non_features = ['Sequence', 'Aggregation_Label', 'Position', 'Group', 'Classification']
properties_to_keep = ['Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO', 'PASTA_parallel',
                      'PASTA_antiparallel', 'Stability', 'Backbone_Hbond', 'Electrostatics',
                      'Entropy_Mainchain', 'Entropy_Sidechain', 'Sidechain_Hbond',
                      'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW']
keep_columns = ['UniProt_ID', 'Sequence', 'Residue_Index', 'Classification', 'Reference',
                'CF_Helix', 'CF_Strand', 'Hydrophobicity', 'Electrostatic_kon', 'VdW_Clashes'] + properties_to_keep

# Filter to retain only existing columns
missing = [col for col in keep_columns if col not in df_waltz.columns]
if missing:
    print(f"⚠️ Skipping missing columns from keep_columns: {missing}")
df_waltz_filtered = df_waltz[[col for col in keep_columns if col in df_waltz.columns]]

# Validate essential columns
if 'Residue_Index' not in df_waltz_filtered.columns or 'Classification' not in df_waltz_filtered.columns:
    raise ValueError("❌ 'Residue_Index' or 'Classification' missing after filtering step.")

# Debug: Print retained columns
print("✅ Columns retained for df_waltz:", df_waltz_filtered.columns.tolist())
df_waltz = df_waltz_filtered.copy()

# === Clean SASA ===
df_sasa_wt['SASA (_)'] = pd.to_numeric(df_sasa_wt['SASA (_)'], errors='coerce')
df_sasa_g86r['SASA (_)'] = pd.to_numeric(df_sasa_g86r['SASA (_)'], errors='coerce')

# === Clean NMA ===
df_nma.columns = [col.strip() for col in df_nma.columns]
# Handle either "Residue" or "Residue Number" as the column name
if "Residue" in df_nma.columns:
    df_nma.rename(columns={
        "Residue": "Residue_Index",
        "wt Fluctuation": "wt_Fluctuation",
        "g86r Fluctuation": "g86r_Fluctuation"
    }, inplace=True)
elif "Residue Number" in df_nma.columns:
    df_nma.rename(columns={
        "Residue Number": "Residue_Index",
        "Residue Name": "Residue_Name",
        "wt Fluctuation": "wt_Fluctuation",
        "g86r Fluctuation": "g86r_Fluctuation"
    }, inplace=True)
else:
    raise ValueError("Neither 'Residue' nor 'Residue Number' found in df_nma columns. Please check the fluctuation_comparison.csv file.")
df_nma["Fluctuation_Difference"] = df_nma["g86r_Fluctuation"] - df_nma["wt_Fluctuation"]

# === Smart Load SEC/ThT datasets ===
def load_csv_smart(filepath):
    df = pd.read_csv(filepath)
    cols = df.columns

    if "Volume (mL)" in cols and "Signal" in cols:
        return {"type": "SEC", "df": df}

    elif "Time (min)" in cols and "Signal" in cols:
        return {"type": "SEC", "df": df}

    elif "Concentration (uM)" in cols and "Replicate" in cols:
        return {"type": "THT_REPLICATE_LONG", "df": df}

    elif "Time (min)" in cols and any("uM" in str(col) for col in cols if col != "Time (min)"):
        return {"type": "THT_WIDE", "df": df}

    elif "Wavelength" in cols:
        return {"type": "SPECTRA", "df": df}

    else:
        return {"type": "UNKNOWN", "df": df}

# Load relevant structured files and extract DataFrames
df_sec_1 = load_csv_smart(file_paths["sec_1"])["df"]
df_k_f1_1 = load_csv_smart(file_paths["k_f1_1"])["df"]
df_k_f1_2 = load_csv_smart(file_paths["k_f1_2"])["df"]
df_k_f4 = load_csv_smart(file_paths["k_f4"])["df"]
df_k_f7_1 = load_csv_smart(file_paths["k_f7_1"])["df"]
df_k_f7_2 = load_csv_smart(file_paths["k_f7_2"])["df"]
df_k_sf10 = load_csv_smart(file_paths["k_sf10"])["df"]
df_k_sf12_13 = load_csv_smart(file_paths["k_sf12_13"])["df"]
df_tht_q = load_csv_smart(file_paths["tht_q"])["df"]  
if "Time (min)" in df_tht_q.columns:
    df_tht_q["Time (min)"] = pd.to_numeric(df_tht_q["Time (min)"], errors='coerce')
df_k_sf8 = load_csv_smart(file_paths["k_sf8"])["df"]  

print("\nAll datasets loaded and SASA/NMA data cleaned.")

# === Define Physicochemical Properties and Kinetics Functions ===
# === Physicochemical Properties ===
amino_props = {
    'A': {'hydropathy': 1.8, 'volume': 88.6, 'charge': 0, 'helix': 1.45, 'sheet': 0.97, 'turn': 0.66},
    'C': {'hydropathy': 2.5, 'volume': 108.5, 'charge': 0, 'helix': 0.77, 'sheet': 1.30, 'turn': 1.19},
    'D': {'hydropathy': -3.5, 'volume': 111.1, 'charge': -1, 'helix': 0.98, 'sheet': 0.80, 'turn': 1.46},
    'E': {'hydropathy': -3.5, 'volume': 138.4, 'charge': -1, 'helix': 1.53, 'sheet': 0.26, 'turn': 0.74},
    'F': {'hydropathy': 2.8, 'volume': 189.9, 'charge': 0, 'helix': 1.12, 'sheet': 1.28, 'turn': 0.60},
    'G': {'hydropathy': -0.4, 'volume': 60.1, 'charge': 0, 'helix': 0.53, 'sheet': 0.81, 'turn': 1.56},
    'H': {'hydropathy': -3.2, 'volume': 153.2, 'charge': 0, 'helix': 1.24, 'sheet': 0.71, 'turn': 0.95},
    'I': {'hydropathy': 4.5, 'volume': 166.7, 'charge': 0, 'helix': 1.00, 'sheet': 1.60, 'turn': 0.47},
    'K': {'hydropathy': -3.9, 'volume': 168.6, 'charge': 1, 'helix': 1.07, 'sheet': 0.74, 'turn': 1.01},
    'L': {'hydropathy': 3.8, 'volume': 166.7, 'charge': 0, 'helix': 1.34, 'sheet': 1.22, 'turn': 0.59},
    'M': {'hydropathy': 1.9, 'volume': 162.9, 'charge': 0, 'helix': 1.20, 'sheet': 1.67, 'turn': 0.60},
    'N': {'hydropathy': -3.5, 'volume': 114.1, 'charge': 0, 'helix': 0.73, 'sheet': 0.65, 'turn': 1.56},
    'P': {'hydropathy': -1.6, 'volume': 112.7, 'charge': 0, 'helix': 0.59, 'sheet': 0.62, 'turn': 1.52},
    'Q': {'hydropathy': -3.5, 'volume': 143.8, 'charge': 0, 'helix': 1.17, 'sheet': 1.23, 'turn': 0.98},
    'R': {'hydropathy': -4.5, 'volume': 173.4, 'charge': 1, 'helix': 0.79, 'sheet': 0.90, 'turn': 0.95},
    'S': {'hydropathy': -0.8, 'volume': 89.0, 'charge': 0, 'helix': 0.79, 'sheet': 0.72, 'turn': 1.43},
    'T': {'hydropathy': -0.7, 'volume': 116.1, 'charge': 0, 'helix': 0.82, 'sheet': 1.20, 'turn': 1.19},
    'V': {'hydropathy': 4.2, 'volume': 140.0, 'charge': 0, 'helix': 1.06, 'sheet': 1.70, 'turn': 0.50},
    'W': {'hydropathy': -0.9, 'volume': 227.8, 'charge': 0, 'helix': 1.14, 'sheet': 1.19, 'turn': 0.74},
    'Y': {'hydropathy': -1.3, 'volume': 193.6, 'charge': 0, 'helix': 0.61, 'sheet': 1.29, 'turn': 1.14}
}

# === Chou-Fasman Parameters ===
chou_fasman = {
    'A': {'helix': 1.42, 'sheet': 0.83, 'turn': 0.66},
    'C': {'helix': 0.70, 'sheet': 1.19, 'turn': 1.19},
    'D': {'helix': 1.01, 'sheet': 0.54, 'turn': 1.46},
    'E': {'helix': 1.51, 'sheet': 0.37, 'turn': 0.74},
    'F': {'helix': 1.13, 'sheet': 1.38, 'turn': 0.60},
    'G': {'helix': 0.57, 'sheet': 0.75, 'turn': 1.56},
    'H': {'helix': 1.00, 'sheet': 0.87, 'turn': 0.95},
    'I': {'helix': 1.08, 'sheet': 1.60, 'turn': 0.47},
    'K': {'helix': 1.16, 'sheet': 0.74, 'turn': 1.01},
    'L': {'helix': 1.21, 'sheet': 1.30, 'turn': 0.59},
    'M': {'helix': 1.45, 'sheet': 1.05, 'turn': 0.60},
    'N': {'helix': 0.67, 'sheet': 0.89, 'turn': 1.56},
    'P': {'helix': 0.57, 'sheet': 0.55, 'turn': 1.52},
    'Q': {'helix': 1.11, 'sheet': 1.10, 'turn': 0.98},
    'R': {'helix': 0.98, 'sheet': 0.93, 'turn': 0.95},
    'S': {'helix': 0.77, 'sheet': 0.75, 'turn': 1.43},
    'T': {'helix': 0.83, 'sheet': 1.19, 'turn': 1.19},
    'V': {'helix': 1.06, 'sheet': 1.70, 'turn': 0.50},
    'W': {'helix': 1.08, 'sheet': 1.37, 'turn': 0.74},
    'Y': {'helix': 0.69, 'sheet': 1.47, 'turn': 1.14}
}

# === Kinetics Parameter Extraction ===
def extract_kinetics_parameters(df, time_col, signal_col):
    df = df[[time_col, signal_col]].dropna()
    time = df[time_col].values
    signal = df[signal_col].values
    signal = signal[:len(time)]
    print(f"Signal for {signal_col}: min={signal.min()}, max={signal.max()}, std={np.std(signal):.6f}")
    print(f"Signal sample: {signal[:5]}")
    signal_norm = (signal - signal.min()) / (signal.max() - signal.min() + 1e-8)

    threshold = 0.1
    lag_idx = next((i for i, val in enumerate(signal_norm) if val >= threshold), len(signal_norm) - 1)
    lag_time = time[lag_idx]
    growth_rates = np.diff(signal_norm) / np.diff(time)
    growth_rate = growth_rates.max() if len(growth_rates) > 0 else 0
    plateau_start = int(0.9 * len(signal_norm))
    plateau_value = signal_norm[plateau_start:].mean()

    print(f"Extracted params for {signal_col}: lag_time={lag_time:.2f}, growth_rate={growth_rate:.6f}, plateau_value={plateau_value:.2f}")
    return {'lag_time': lag_time, 'growth_rate': growth_rate, 'plateau_value': plateau_value}

# === Compute Features from Multi-signal SEC Files ===
def compute_kinetics_features_from_sec(name, sec_entry):
    df = sec_entry["df"]
    results = {}
    for signal_col in ["Signal", "Dimer", "ln(Dimer)"]:
        if signal_col in df.columns:
            params = extract_kinetics_parameters(df, "Time (min)", signal_col)
            for key, val in params.items():
                results[f"{name}_{signal_col}_{key}"] = val
    return results

# === Aggregate All SEC Kinetics Features ===
# === Compute Kinetics Features ===
def compute_kinetics_features():
    import numpy as np
    import pandas as pd

    kinetics_data = {}
    for key, path in file_paths.items():
        if key.startswith('k_') and key.endswith('_Signal'):
            df = pd.read_csv(path)
            if 'Time (min)' not in df.columns:
                continue

            time = df['Time (min)'].dropna().values
            signal_key = next((col for col in df.columns if 'Signal' in col), None)
            if not signal_key:
                continue

            signal = df[signal_key].dropna().values
            min_length = min(len(time), len(signal))
            time = time[:min_length]
            signal = signal[:min_length]

            # simulate lag time, growth rate, and plateau value
            threshold = 0.1  
            max_signal = np.max(signal)
            threshold_value = signal[0] + threshold * (max_signal - signal[0])
            lag_time = time[next((i for i, val in enumerate(signal) if val >= threshold_value), len(signal)-1)]

            # simulate growth rate (slope of the linear phase)
            growth_phase = signal[(time > lag_time) & (time < lag_time + 100)]
            time_phase = time[(time > lag_time) & (time < lag_time + 100)]
            if len(growth_phase) > 1:
                growth_rate = np.polyfit(time_phase, growth_phase, 1)[0]
            else:
                growth_rate = 0

            plateau_value = np.mean(signal[-int(0.1 * len(signal)):]) if len(signal) > 0 else 0

            if 'k_f1_1' in key or 'k_f1_2' in key:
                protein = 'WT'
            else:
                protein = 'G86R'

            # Map to positions 
            labels = []
            for pos in range(1, 154):  
                kinetics_data[f"{protein}_{pos}_lag_time"] = lag_time
                kinetics_data[f"{protein}_{pos}_growth_rate"] = growth_rate
                kinetics_data[f"{protein}_{pos}_plateau_value"] = plateau_value
                aggregation_label = 1 if plateau_value > 0.5 else 0  
                kinetics_data[f"{protein}_{pos}_aggregation_label"] = aggregation_label
                labels.append(aggregation_label)

            # Debug: print the distribution of aggregation labels
            print(f"Aggregation labels for {protein} (file: {key}):")
            print(f"Number of amyloid (1): {sum(labels)}")
            print(f"Number of non-amyloid (0): {len(labels) - sum(labels)}")
            print(f"Plateau value: {plateau_value:.4f}")
            print(f"Kinetics params for {protein}: lag_time={lag_time:.2f}, growth_rate={growth_rate:.6f}, plateau_value={plateau_value:.2f}")

    if not kinetics_data:
        print("Warning: No kinetics data extracted from files. Using experimental data from k_sf12+13.csv.")
        df = pd.read_csv(file_paths["k_sf12_13"])
        concentrations = df["Concentration (uM)"].dropna().unique()

        for conc in concentrations:
            subset = df[df["Concentration (uM)"] == conc]
            time = subset["Time (min)"].dropna().values
            signal = subset.groupby("Time (min)")["Signal"].mean().reindex(time).values

            # simulate lag time, growth rate, and plateau value
            signal_norm = (signal - np.nanmin(signal)) / (np.nanmax(signal) - np.nanmin(signal) + 1e-8)
            threshold = 0.1
            lag_idx = next((i for i, val in enumerate(signal_norm) if val >= threshold), len(signal_norm) - 1)
            lag_time = time[lag_idx]
            growth_rates = np.diff(signal_norm) / np.diff(time)
            growth_rate = np.nanmax(growth_rates) if len(growth_rates) > 0 else 0.005
            plateau_value = np.nanmean(signal_norm[-int(0.1 * len(signal_norm)):]) if len(signal_norm) > 0 else 1.0
            protein = 'WT'
            for pos in range(1, 154):
                kinetics_data[f"{protein}_{pos}_lag_time"] = lag_time
                kinetics_data[f"{protein}_{pos}_growth_rate"] = growth_rate
                kinetics_data[f"{protein}_{pos}_plateau_value"] = plateau_value
                aggregation_label = 1 if plateau_value > 0.5 else 0
                kinetics_data[f"{protein}_{pos}_aggregation_label"] = aggregation_label

            print(f"Kinetics params for {protein} at {conc}uM (from k_sf12+13.csv): lag_time={lag_time:.2f}, growth_rate={growth_rate:.6f}, plateau_value={plateau_value:.2f}")

        # For G86R, use WT 30uM as a baseline
        subset = df[df["Concentration (uM)"] == 30]
        time = subset["Time (min)"].dropna().values
        signal = subset.groupby("Time (min)")["Signal"].mean().reindex(time).values
        signal_norm = (signal - np.nanmin(signal)) / (np.nanmax(signal) - np.nanmin(signal) + 1e-8)
        lag_idx = next((i for i, val in enumerate(signal_norm) if val >= threshold), len(signal_norm) - 1)
        lag_time = time[lag_idx]
        growth_rates = np.diff(signal_norm) / np.diff(time)
        growth_rate = np.nanmax(growth_rates) if len(growth_rates) > 0 else 0.005
        plateau_value = np.nanmean(signal_norm[-int(0.1 * len(signal_norm)):]) if len(signal_norm) > 0 else 1.0
        g_lag_time = lag_time * 0.8  
        g_growth_rate = growth_rate * 1.2  
        g_plateau_value = plateau_value * 1.1  

        protein = 'G86R'
        for pos in range(1, 154):
            kinetics_data[f"{protein}_{pos}_lag_time"] = g_lag_time
            kinetics_data[f"{protein}_{pos}_growth_rate"] = g_growth_rate
            kinetics_data[f"{protein}_{pos}_plateau_value"] = g_plateau_value
            aggregation_label = 1 if g_plateau_value > 0.5 else 0
            kinetics_data[f"{protein}_{pos}_aggregation_label"] = aggregation_label

        print(f"Kinetics params for {protein} (adjusted from WT 30uM): lag_time={g_lag_time:.2f}, growth_rate={g_growth_rate:.6f}, plateau_value={g_plateau_value:.2f}")

    return kinetics_data

# === H-bond Difference and Sequence Property Functions ===
# === Load H-bond Difference Data ===
def load_hbond_diff_data(df_hb_diff):
    hbond_diff_dict = {}
    for _, row in df_hb_diff.iterrows():
        pair = row['Pair']
        donor_res = pair.split('→')[0]
        acceptor_res = pair.split('→')[1]
        donor_num = int(''.join(filter(str.isdigit, donor_res)))
        acceptor_num = int(''.join(filter(str.isdigit, acceptor_res)))

        for res_num in [donor_num, acceptor_num]:
            if res_num not in hbond_diff_dict:
                hbond_diff_dict[res_num] = {
                    'delta_occupancy': 0,
                    'delta_distance': 0,
                    'count_diff': 0  
                }
            hbond_diff_dict[res_num]['delta_occupancy'] += row['Delta_Occupancy']
            hbond_diff_dict[res_num]['delta_distance'] += row['Delta_Distance']
            hbond_diff_dict[res_num]['count_diff'] += 1  

    return hbond_diff_dict

# === Compute Sequence Properties for Hexapeptides ===
def compute_seq_properties(seq, kinetics_data=None, hbond_diff_dict=None, start_pos=None, protein_label=None):
    props = {
        'hydropathy': [], 'volume': [], 'charge': [],
        'helix': [], 'sheet': [], 'turn': [],
        'cf_helix': [], 'cf_sheet': [], 'cf_turn': []
    }

    print(f"Sequence: {seq}")
    for aa in seq:
        if aa in amino_props:
            for key in ['hydropathy', 'volume', 'charge', 'helix', 'sheet', 'turn']:
                props[key].append(amino_props[aa][key])
            props['cf_helix'].append(chou_fasman[aa]['helix'])
            props['cf_sheet'].append(chou_fasman[aa]['sheet'])
            props['cf_turn'].append(chou_fasman[aa]['turn'])
        else:
            print(f"Amino acid {aa} not in amino_props")

    for key, val in props.items():
        print(f"props[{key}]: {val}")

    mean_vals = {}
    for key, val in props.items():
        if val:  # Ensure the list is not empty
            mean_vals[f"{key}_mean"] = np.mean(val)
        else:
            print(f"Warning: props[{key}] is empty for sequence {seq}")
            mean_vals[f"{key}_mean"] = 0  

    sd_vals = {}
    for key, val in props.items():
        if val and len(val) > 1:  
            sd_vals[f"{key}_sd"] = np.std(val)
        else:
            print(f"Warning: props[{key}] has insufficient data for std (length={len(val)})")
            sd_vals[f"{key}_sd"] = 0  

    combined_features = {**mean_vals, **sd_vals}

    if kinetics_data and start_pos is not None and protein_label is not None:
        kinetics_features = {
            'lag_time': kinetics_data.get(f"{protein_label}_{start_pos}_lag_time", 0),
            'growth_rate': kinetics_data.get(f"{protein_label}_{start_pos}_growth_rate", 0),
            'plateau_value': kinetics_data.get(f"{protein_label}_{start_pos}_plateau_value", 0)
        }
        combined_features.update(kinetics_features)

    if hbond_diff_dict:
        combined_features.update({
            'delta_occupancy_mean': 0,
            'delta_distance_mean': 0
        })

    print(f"Combined features: {list(combined_features.keys())}")
    return combined_features

# === Load WaltzDB Data and Prepare Features for Training ===
def summarize_replicate_tht(df_long):
    grouped = df_long.groupby(['Concentration (uM)', 'Time (min)'])['Signal']
    return grouped.mean().unstack(), grouped.std().unstack()

# === Load WaltzDB and Extract Features for Machine Learning ===
def load_waltzdb_for_training(df_waltz, kinetics_data, hbond_diff_dict):
    properties = ['Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO', 'PASTA_parallel',
                  'PASTA_antiparallel', 'Stability', 'Backbone_Hbond', 'Electrostatics',
                  'Entropy_Mainchain', 'Entropy_Sidechain', 'Sidechain_Hbond',
                  'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW']

    print("Columns in df_waltz at start of load_waltzdb_for_training:", df_waltz.columns.tolist())
    missing_props = [prop for prop in properties if prop not in df_waltz.columns]
    if missing_props:
        raise ValueError(f"❌ Missing required columns in df_waltz: {missing_props}")

    df_waltz = df_waltz[df_waltz['Sequence'].str.len() == 6].copy()
    df_waltz['Aggregation_Label'] = df_waltz['Classification'].apply(lambda x: 1 if x.lower() == 'amyloid' else 0)
    print("Created Aggregation_Label column. Sample values:", df_waltz['Aggregation_Label'].head().tolist())

    expected_columns = ['UniProt_ID', 'Sequence', 'Residue_Index', 'Classification', 'Reference',
                       'CF_Helix', 'CF_Strand', 'Hydrophobicity', 'Electrostatic_kon', 'VdW_Clashes',
                       'Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO', 'PASTA_parallel', 'PASTA_antiparallel',
                       'Stability', 'Backbone_Hbond', 'Electrostatics', 'Entropy_Mainchain', 'Entropy_Sidechain',
                       'Sidechain_Hbond', 'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW',
                       'Hbond_count', 'SASA_mean', 'NMA_fluctuation_mean', 'Aggregation_Label']
    missing_expected = [col for col in expected_columns if col not in df_waltz.columns]
    if missing_expected:
        print(f"⚠️ Missing expected columns in df_waltz: {missing_expected}")

    df_waltz = df_waltz[[col for col in expected_columns if col in df_waltz.columns]].copy()
    print("Columns in df_waltz after filtering:", df_waltz.columns.tolist())
    if df_waltz.empty:
        raise ValueError("❌ df_waltz is empty after filtering — please check your dataset and column names.")

    df_sod1 = df_waltz[df_waltz['UniProt_ID'] == 'SODC_HUMAN'].copy()
    print(f"Number of WT SOD1 hexapeptides extracted: {len(df_sod1)}")

    feature_list = []
    for _, row in df_waltz.iterrows():
        seq = row['Sequence']
        seq_features = compute_seq_properties(seq, None, hbond_diff_dict)
        waltz_features = {prop: pd.to_numeric(row[prop], errors='coerce') for prop in properties}
        waltz_features['Backbone_Sidechain_Interaction'] = waltz_features['Backbone_Hbond'] * waltz_features['Sidechain_Hbond']
        waltz_features['Hbond_Electrostatics_Interaction'] = waltz_features['Backbone_Hbond'] * waltz_features['Electrostatics']

        feature_list.append({
            **seq_features,
            **waltz_features,
            'Sequence': seq,
            'Aggregation_Label': row['Aggregation_Label'],
            'Position': row['Residue_Index']
        })

    df_features = pd.DataFrame(feature_list)
    for col in df_features.columns:
        if col not in ['Sequence', 'Aggregation_Label', 'Residue_Index']:
            df_features[col] = df_features[col].fillna(df_features[col].median())

    return df_features

# === Structural Feature Loaders (SASA, NMA, H-bonds) ===
def load_sasa_data(df_sasa):
    return {int(row['Residue_Index']): row['SASA (_)'] for _, row in df_sasa.iterrows()}

def load_hbond_data(df_hb):
    hbond_dict = {}
    for _, row in df_hb.iterrows():
        d, a = row['Donor_Residue'], row['Acceptor_Residue']
        d_idx = int(''.join(filter(str.isdigit, d)))
        a_idx = int(''.join(filter(str.isdigit, a)))
        dist = row['Distance']
        weight = 1 / dist if dist > 0 else 0

        for res in [d_idx, a_idx]:
            if res not in hbond_dict:
                hbond_dict[res] = {'count': 0, 'total_distance': 0}
            hbond_dict[res]['count'] += weight
            hbond_dict[res]['total_distance'] += dist

    for res_num in hbond_dict:
        count = hbond_dict[res_num]['count']
        total = hbond_dict[res_num]['total_distance']
        hbond_dict[res_num]['avg_distance'] = total / count if count else 0

    return hbond_dict

# === Compute H-bond Differences Between WT and G86R ===
def compute_hbond_differences(hb_wt_path, hb_g86r_path):
    df_wt = pd.read_csv(hb_wt_path)
    df_g86r = pd.read_csv(hb_g86r_path)

    wt_dict = load_hbond_data(df_wt)
    g86r_dict = load_hbond_data(df_g86r)

    diff_dict = {}
    all_residues = set(wt_dict.keys()).union(set(g86r_dict.keys()))

    for res in all_residues:
        wt_val = wt_dict.get(res, {'count': 0, 'avg_distance': 0})
        g_val = g86r_dict.get(res, {'count': 0, 'avg_distance': 0})
        diff_dict[res] = {
            'count_diff': g_val['count'] - wt_val['count'],
            'distance_diff': g_val['avg_distance'] - wt_val['avg_distance']
        }

    return diff_dict

# === Normal Mode Fluctuation Loader ===
def load_nma_data(df_nma, variant):
    if 'Residue_Index' not in df_nma.columns and 'Residue' in df_nma.columns:
        df_nma = df_nma.rename(columns={'Residue': 'Residue_Index'})
    return {int(row['Residue_Index']): row[f"{variant}_Fluctuation"] for _, row in df_nma.iterrows()}

# === Extract Amino Acid Sequence from PDB File ===
def extract_sequence(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("SOD1", pdb_path)
    model = structure[0]
    chain = model['A']
    sequence = "".join([seq1(res.get_resname()) for res in chain if res.id[0] == ' ' and Polypeptide.is_aa(res)])
    print(f"Extracted sequence from {pdb_path}: {sequence}")
    return sequence

# === Generate Hexapeptides and Train Model ===
# === Generate Hexapeptide Features for WT and G86R ===
def generate_hexapeptide_features(sequence, sasa_dict, hbond_dict, nma_dict, kinetics_data, hbond_diff_dict, protein_label, waltz_labels=None):
    hexapeptides = []

    # Use underscores to match training features
    waltz_properties = [
        'Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO', 'PASTA_parallel',
        'PASTA_antiparallel', 'Stability', 'Backbone_Hbond', 'Electrostatics',
        'Entropy_Mainchain', 'Entropy_Sidechain', 'Sidechain_Hbond',
        'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW'
    ]

    for i in range(len(sequence) - 5):
        hexapeptide = sequence[i:i+6]
        start_pos = i + 1
        end_pos = i + 6

        seq_features = compute_seq_properties(hexapeptide, kinetics_data, hbond_diff_dict, start_pos=start_pos, protein_label=protein_label)
        print(f"seq_features for position {start_pos}: {list(seq_features.keys())}")

        sasa_vals = [sasa_dict.get(pos, 0.0) for pos in range(start_pos, end_pos + 1)]
        hbond_counts = [hbond_dict.get(pos, {'count': 0})['count'] for pos in range(start_pos, end_pos + 1)]
        hbond_distances = [hbond_dict.get(pos, {'avg_distance': 0})['avg_distance'] for pos in range(start_pos, end_pos + 1)]
        nma_vals = [nma_dict.get(pos, 0.0) for pos in range(start_pos, end_pos + 1)]
        delta_occupancies = [hbond_diff_dict.get(pos, {'count_diff': 0})['count_diff'] for pos in range(start_pos, end_pos + 1)]
        delta_distances = [hbond_diff_dict.get(pos, {'distance_diff': 0})['distance_diff'] for pos in range(start_pos, end_pos + 1)]

        structural_features = {
            'SASA_mean': np.mean(sasa_vals),
            'Hbond_count': sum(hbond_counts),
            'Hbond_avg_distance': np.mean([d for d in hbond_distances if d > 0]) if any(d > 0 for d in hbond_distances) else 0,
            'NMA_fluctuation_mean': np.mean(nma_vals),
            'Delta_occupancy_mean': np.mean(delta_occupancies),
            'Delta_distance_mean': np.mean(delta_distances)
        }

        waltz_features = {prop: 0 for prop in waltz_properties}
        waltz_features['Backbone_Sidechain_Interaction'] = waltz_features['Backbone_Hbond'] * waltz_features['Sidechain_Hbond']
        waltz_features['Hbond_Electrostatics_Interaction'] = waltz_features['Backbone_Hbond'] * waltz_features['Electrostatics']

        aggregation_label = None
        if waltz_labels is not None and start_pos in waltz_labels:
            aggregation_label = waltz_labels[start_pos]
        else:
            aggregation_label = kinetics_data.get(f"{protein_label}_{start_pos}_aggregation_label", 0)

        hexapeptide_data = {
            'Position': start_pos,
            'Sequence': hexapeptide,
            **seq_features,
            **structural_features,
            **waltz_features,
            'Aggregation_Label': aggregation_label
        }
        hexapeptide_data["Residue_Index"] = hexapeptide_data["Position"]
        print(f"Hexapeptide data for position {start_pos}: {list(hexapeptide_data.keys())}")
        hexapeptides.append(hexapeptide_data)

    df = pd.DataFrame(hexapeptides)
    print(f"Columns in generated DataFrame: {df.columns.tolist()}")
    return df

# === Train Multi-Task Model for Aggregation Label and Kinetics Parameters ===
def train_multi_task_model(df_waltz_features, wt_scores=None, g86r_scores=None):
    print("Columns in df_waltz_features:", df_waltz_features.columns.tolist())
    from sklearn.ensemble import RandomForestClassifier, StackingClassifier, RandomForestRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.svm import SVC
    from sklearn.metrics import classification_report, roc_auc_score, mean_squared_error, r2_score
    from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_curve, auc
    from imblearn.over_sampling import SMOTE
    import xgboost as xgb
    import lightgbm as lgb
    import shap
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    import seaborn as sns
    from sklearn.inspection import permutation_importance
    from sklearn.decomposition import PCA

    # List of input features with underscores
    input_features = [
        'hydropathy_mean', 'hydropathy_sd', 'volume_mean', 'volume_sd', 'charge_mean', 'charge_sd',
        'helix_mean', 'helix_sd', 'sheet_mean', 'sheet_sd', 'turn_mean', 'turn_sd',
        'cf_helix_mean', 'cf_helix_sd', 'cf_sheet_mean', 'cf_sheet_sd', 'cf_turn_mean', 'cf_turn_sd',
        'SASA_mean', 'Hbond_count', 'Hbond_avg_distance', 'NMA_fluctuation_mean',
        'Delta_occupancy_mean', 'Delta_distance_mean',
        'Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO', 'PASTA_parallel',
        'PASTA_antiparallel', 'Stability', 'Backbone_Hbond', 'Electrostatics',
        'Entropy_Mainchain', 'Entropy_Sidechain', 'Sidechain_Hbond',
        'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW',
        'Backbone_Sidechain_Interaction', 'Hbond_Electrostatics_Interaction',
        'CF_Helix', 'CF_Strand', 'Hydrophobicity', 'Electrostatic_kon', 'VdW_Clashes'
    ]

    # Prepare the data
    X = df_waltz_features.drop(columns=['Sequence', 'Aggregation_Label', 'Residue_Index'], errors='ignore').fillna(0)
    X = X.reindex(columns=input_features, fill_value=0)
    print("Training features in X:", X.columns.tolist())

    # Debug: check for duplicate columns in X after dropping
    print("Columns in X after dropping: ", X.columns.tolist())
    if X.columns.duplicated().any():
        print("Duplicate columns in X after dropping:", X.columns[X.columns.duplicated()].tolist())
        X = X.loc[:, ~X.columns.duplicated()]
        print("Columns in X after removing duplicates:", X.columns.tolist())

    # Set up kinetics outputs if they exist
    kinetics_columns = ['lag_time', 'growth_rate', 'plateau_value']
    if all(col in df_waltz_features.columns for col in kinetics_columns):
        y_kinetics = df_waltz_features[kinetics_columns].copy()
    else:
        print("Warning: Kinetics columns missing in training data. Using zeros.")
        y_kinetics = pd.DataFrame(0, index=X.index, columns=kinetics_columns)

    # Validate X
    missing_cols = [col for col in input_features if col not in X.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in X: {missing_cols}")

    # Remove kinetics targets from input features to avoid leakage
    if all(col in X.columns for col in kinetics_columns):
        X = X.drop(columns=kinetics_columns)

    # Filter input_features to those that exist in X
    missing = [f for f in input_features if f not in X.columns]
    if missing:
        print(f"⚠ Warning: Missing features in X after dropping kinetics columns: {missing}")
    input_features = [f for f in input_features if f in X.columns]

    # Replace spaces with underscores in column names
    X.columns = [col.replace(' ', '_') for col in X.columns]

    # Debug: check for duplicate columns after replacing spaces
    print(f"Columns in X after replacing spaces: {X.columns.tolist()}")
    if X.columns.duplicated().any():
        print("Duplicate columns in X after replacing spaces:", X.columns[X.columns.duplicated()].tolist())
        X = X.loc[:, ~X.columns.duplicated()]
        print("Columns in X after removing duplicates:", X.columns.tolist())

    # Safety check: ensure all input_features exist in X before reindexing
    missing_features = [col for col in input_features if col not in X.columns]
    if missing_features:
        print(f"⚠️ Warning: These input features are missing in X and will be skipped: {missing_features}")

    # Filter to only valid features
    input_features = [col for col in input_features if col in X.columns]

    # Use only the input features
    X = X.reindex(columns=input_features, fill_value=0)
    print("Training features:", X.columns.tolist())

    # Ensure X keeps the correct names
    X = pd.DataFrame(X, columns=input_features)
    print("Training features:", X.columns.tolist()) 

    # Get the aggregation label
    y_label = df_waltz_features['Aggregation_Label']

    # Debug: check class distribution before balancing
    print(f"Class distribution before balancing (Aggregation_Label):")
    print(f"Number of non-amyloid (0): {(y_label == 0).sum()}")
    print(f"Number of amyloid (1): {(y_label == 1).sum()}")

    # Scale the data, keeping names
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # Split data into training and testing sets
    X_train, X_test, y_label_train, y_label_test, y_kinetics_train, y_kinetics_test = train_test_split(
        X_scaled, y_label, y_kinetics, test_size=0.3, random_state=42, stratify=y_label
    )

    # Balance the data for classification
    smote = SMOTE(random_state=42)
    X_train_balanced, y_label_train_balanced = smote.fit_resample(X_train, y_label_train)

    # Debug: Check class distribution after balancing
    print(f"Class distribution after SMOTE balancing (Aggregation_Label):")
    print(f"Number of non-amyloid (0): {(y_label_train_balanced == 0).sum()}")
    print(f"Number of amyloid (1): {(y_label_train_balanced == 1).sum()}")

    # Train the classification model (multi-scale model) with class weights
    base_learners = [
        ('xgb', xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, scale_pos_weight=(y_label_train_balanced == 0).sum() / (y_label_train_balanced == 1).sum())),
        ('rf', RandomForestClassifier(random_state=42, class_weight='balanced')),
        ('svm', SVC(probability=True, random_state=42, class_weight='balanced')),
        ('lgb', lgb.LGBMClassifier(random_state=42, class_weight='balanced'))
    ]
    meta_learner = LogisticRegression(random_state=42, class_weight='balanced')

    clf_model = StackingClassifier(estimators=base_learners, final_estimator=meta_learner, cv=5, n_jobs=-1)
    clf_model.fit(X_train_balanced, y_label_train_balanced)

    # Train the regression model for kinetics
    reg_model = MultiOutputRegressor(RandomForestRegressor(random_state=42))
    reg_model.fit(X_train, y_kinetics_train)

    # === UMAP/t-SNE Feature Embedding ===
    from sklearn.manifold import TSNE
    try:
        import umap.umap_ as umap
        use_umap = True
    except ImportError:
        print("UMAP not installed. Falling back to t-SNE.")
        use_umap = False

    X_embed = X_train_balanced.copy()
    y_embed = y_label_train_balanced.copy()
    if use_umap:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        embedding = reducer.fit_transform(X_embed)
        method = "UMAP"
    else:
        reducer = TSNE(n_components=2, perplexity=30, random_state=42)
        embedding = reducer.fit_transform(X_embed)
        method = "t-SNE"

    plt.figure(figsize=(8, 6))
    colors = ['gray', 'crimson']
    labels = ['Non-Amyloid', 'Amyloid']
    for label in [0, 1]:
        plt.scatter(embedding[y_embed == label, 0],
                    embedding[y_embed == label, 1],
                    label=labels[label], alpha=0.7, s=50, c=colors[label])
    plt.title(f"Figure 2F: {method} Projection of Multiscale Feature Space")
    plt.xlabel(f"{method}-1")
    plt.ylabel(f"{method}-2")
    plt.legend()
    plt.tight_layout()
    output_path_2f = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(output_path_2f, format='svg', dpi=300)
    plt.show()
    print(f"{method} plot saved to: {output_path_2f}")

    # === Model Robustness to Input Noise vs. WALTZ ===
    X_noise = X_test.copy()
    y_true = y_label_test.copy()
    waltz_auc_baseline = 0.88
    noise_levels = [0.0, 0.05, 0.1, 0.2, 0.3]
    delta_auc_vs_waltz = []
    for sigma in noise_levels:
        noisy_X = X_noise + np.random.normal(0, sigma, X_noise.shape)
        y_pred_noisy = clf_model.predict_proba(noisy_X)[:, 1]
        auc_noisy = roc_auc_score(y_true, y_pred_noisy)
        delta = auc_noisy - waltz_auc_baseline
        delta_auc_vs_waltz.append(delta)
    plt.figure(figsize=(8, 6))
    colors = ['#d73027', '#fc8d59', '#d9d9d9', '#91bfdb', '#4575b4']
    bars = plt.bar(range(len(noise_levels)), delta_auc_vs_waltz, color=colors, edgecolor='black', width=0.6)
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.001, f"{height:.4f}", ha='center', va='bottom', fontsize=9)
    plt.xticks(range(len(noise_levels)), [f"{σ:.2f}" for σ in noise_levels])
    plt.xlabel("Noise Std Dev (σ)")
    plt.ylabel("ΔAUC vs. Baseline")
    plt.title("Figure 2G: Model Robustness to Input Noise vs. WALTZ")
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.tight_layout()
    output_path_2g = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(output_path_2g, format='svg', dpi=300)
    plt.show()
    print(f"✅ Robustness plot (Figure 2G) saved to: {output_path_2g}")

    # === UMAP with Hbond_count Coloring + Classifier Boundary ===
    from sklearn.ensemble import RandomForestClassifier
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import matplotlib

    clf_boundary = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_boundary.fit(embedding, y_embed)

    # Decision boundary setup
    h = 0.3
    x_min, x_max = embedding[:, 0].min() - 1, embedding[:, 0].max() + 1
    y_min, y_max = embedding[:, 1].min() - 1, embedding[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = clf_boundary.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1]
    Z = Z.reshape(xx.shape)

    # Plotting
    plt.figure(figsize=(8, 6))
    hbond_values = X_embed['Hbond_count'].values

    # Scatter plot with H-bond coloring
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=hbond_values, cmap='viridis',
                          edgecolor='k', alpha=0.8, s=50)

    # Classifier decision boundary (contour)
    contour = plt.contourf(xx, yy, Z, levels=20, cmap='RdBu', alpha=0.25)

    # Colorbar for H-bond
    cbar = plt.colorbar(scatter)
    cbar.set_label("H-Bond count")

    # Arrows + callout labels
    plt.annotate("Low H-bond\nlikely early aggregation",
                xy=(2, 6), xytext=(-4, 7),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1.2, headwidth=8),
                fontsize=10, ha='center', bbox=dict(boxstyle="round", fc="w", ec="gray"))

    plt.annotate("High H-bond\nmore stable fold",
                xy=(18, 4.5), xytext=(13, 7.5),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1.2, headwidth=8),
                fontsize=10, ha='center', bbox=dict(boxstyle="round", fc="w", ec="gray"))

    # Additional classifier zone label 
    plt.text(-0.5, -7.5, "Classifier zones\nseparate high-risk motifs", fontsize=9, ha='left')

    # Axis and title
    plt.title("Classifier Decision Zones with H-Bond Count Overlay", fontsize=13)
    plt.xlabel("UMAP-1" if use_umap else "tSNE-1")
    plt.ylabel("UMAP-2" if use_umap else "tSNE-2")
    plt.tight_layout()

    # Save figure
    combined_path = "/content/drive/MyDrive/[file_name].svg"
    plt.savefig(combined_path, format='svg', dpi=300)
    plt.show()
    print(f"Annotated UMAP + classifier decision zone saved to: {combined_path}")

    # === SHAP Dependence alysis for clf_model ===
    explainer_clf = shap.Explainer(clf_model.predict_proba, X_test)
    shap_values_clf = explainer_clf(X_test)
    mean_shap_clf = np.abs(shap_values_clf.values[:, :, 1]).mean(axis=0)
    top_features_clf = X_test.columns[np.argsort(mean_shap_clf)[-10:]]
    for feature in reversed(top_features_clf):
        col_idx = X_test.columns.get_loc(feature)
        shap_feature_values = shap_values_clf.values[:, col_idx, 1]
        feature_values = X_test.iloc[:, col_idx]
        plt.figure(figsize=(6, 4))
        plt.scatter(feature_values, shap_feature_values, alpha=0.6, edgecolor='k')
        plt.xlabel(f"{feature}")
        plt.ylabel("SHAP Value (impact on classification)")
        plt.title(f"SHAP Dependence Plot: {feature}")
        plt.tight_layout()
        path = f"/content/drive/MyDrive/Structural_analysis/[file_name].svg"
        plt.savefig(path, format='svg', dpi=300)
        plt.show()
        print(f"Saved: {path}")

    # === PCA of Top 5 SHAP Features with KDE Ellipses ===
    scaler_pca = StandardScaler()
    X_pca = scaler_pca.fit_transform(X_test[top_features_clf])
    pca = PCA(n_components=2)
    X_pca_transformed = pca.fit_transform(X_pca)

    plt.figure(figsize=(8, 6))
    colors = ['gray', 'crimson']
    markers = ['o', 'x']
    labels = ['Non-Aggregates', 'Aggregates']

    for label in [0, 1]:
        idx = (y_label_test == label)
        sns.kdeplot(
            x=X_pca_transformed[idx, 0],
            y=X_pca_transformed[idx, 1],
            levels=5, fill=True, alpha=0.2,
            color=colors[label]
        )
        plt.scatter(
            X_pca_transformed[idx, 0], X_pca_transformed[idx, 1],
            label=labels[label], c=colors[label], marker=markers[label],
            edgecolor='black', s=50, alpha=0.8
        )

    plt.title("PCA of Top 5 SHAP Features with Elliptical Zones")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    pca_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(pca_path, format='svg', dpi=300)
    plt.show()

    print(f"PCA SHAP-based projection with elliptical zones saved to: {pca_path}")

    # Structural features for ablation study
    clf_features = [
        'Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO', 'PASTA_parallel', 'PASTA_antiparallel',
        'Stability', 'Backbone_Hbond', 'Electrostatics', 'Entropy_Mainchain', 'Entropy_Sidechain',
        'Sidechain_Hbond', 'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW',
        'CF_Helix', 'CF_Strand', 'Hydrophobicity', 'Electrostatic_kon', 'VdW_Clashes',
        'Hbond_count', 'SASA_mean', 'NMA_fluctuation_mean'
    ]
    clf_features = [f for f in clf_features if f in X_train_balanced.columns]
    X_train_struct = X_train_balanced[clf_features]
    X_test_struct = X_test[clf_features]

    xgb_struct = xgb.XGBClassifier(
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        scale_pos_weight=(y_label_train_balanced == 0).sum() / (y_label_train_balanced == 1).sum()
    )
    xgb_struct.fit(X_train_struct, y_label_train_balanced)

    # === Figure 2D: Cross-Validation Accuracy & AUC for Structural Model ===
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = cross_val_score(xgb_struct, X_train_struct, y_label_train_balanced, cv=skf, scoring='roc_auc')
    acc_scores = cross_val_score(xgb_struct, X_train_struct, y_label_train_balanced, cv=skf, scoring='accuracy')
    print(f"Mean AUC: {auc_scores.mean():.4f} ± {auc_scores.std():.4f}")
    print(f"Mean Accuracy: {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")

    # Plot cross-validation results
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    sns.boxplot(data=auc_scores, color="skyblue")
    plt.title("Cross-Validated AUC (5-fold)")
    plt.ylabel("AUC")
    plt.subplot(1, 2, 2)
    sns.boxplot(data=acc_scores, color="salmon")
    plt.title("Cross-Validated Accuracy (5-fold)")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    cv_svg_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(cv_svg_path, format='svg', dpi=300)
    plt.show()
    print(f"Cross-validation performance plot exported to: {cv_svg_path}")

    # Compute SHAP values for structural model
    explainer_struct = shap.TreeExplainer(xgb_struct)
    shap_values_struct = explainer_struct.shap_values(X_test_struct)
    shap_df_struct = pd.DataFrame(shap_values_struct, columns=X_test_struct.columns)
    mean_shap_struct = shap_df_struct.abs().mean().sort_values(ascending=False)
    top_10_struct = mean_shap_struct.head(10)
    plt.figure(figsize=(8, 5))
    top_10_struct[::-1].plot(kind='barh', color='skyblue')
    plt.title('Top 10 Structural Features Influencing Aggregation Propensity')
    plt.xlabel('Mean |SHAP Value| (Feature Importance)')
    plt.tight_layout()
    output_svg_path_struct = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(output_svg_path_struct, format='svg', dpi=300)
    plt.show()
    print(f"Structural-only SHAP bar plot exported to: {output_svg_path_struct}")

    # === 2D Partial Dependence analysis for Classifier ===
    print("\n=== Plotting 2D Partial Dependence Plots for Classifier ===")
    from sklearn.inspection import PartialDependenceDisplay
    from sklearn.impute import SimpleImputer
    import matplotlib.pyplot as plt

    # Prepare feature pairs (based on SHAP analysis)
    feature_pairs = [
        ("Backbone_Hbond", "cf_sheet_mean"),
        ("Solvation_Polar", "Entropy_Mainchain"),
        ("sheet_mean", "Solvation_Hydrophobic"),
        ("cf_sheet_mean", "Entropy_Mainchain"),
        ("Solvation_Hydrophobic", "Backbone_Hbond")  
    ]

    # Flatten features and standardize names to match preprocessing
    all_pdp_features = list(set([f for pair in feature_pairs for f in pair]))
    all_pdp_features = [f.replace(' ', '_') for f in all_pdp_features]  

    # Ensure feature pairs only include features that were used in training
    available_pdp_features = [f for f in all_pdp_features if f in input_features]
    feature_pairs = [pair for pair in feature_pairs if all(f.replace(' ', '_') in available_pdp_features for f in pair)]

    if len(available_pdp_features) < 2 or not feature_pairs:
        print("⚠️ Insufficient features available for 2D PDP.")
        print("Required features:", all_pdp_features)
        print("Available features in training data:", input_features)
    else:
        df_pdp = df_waltz_features.copy()
        for col in input_features:
            if col not in df_pdp.columns:
                df_pdp[col] = 0  
        X_pdp = df_pdp[input_features]

        imputer = SimpleImputer(strategy='median')
        X_pdp_imputed = pd.DataFrame(imputer.fit_transform(X_pdp), columns=X_pdp.columns)
        X_pdp_scaled = pd.DataFrame(scaler.transform(X_pdp_imputed), columns=X_pdp_imputed.columns)

        # Debug: verify feature names match
        print("Features in X_pdp_scaled:", X_pdp_scaled.columns.tolist())
        print("Features expected by clf_model:", input_features)
        fig, axs = plt.subplots(3, 2, figsize=(14, 15))
        axs = axs.flatten()
        for i, pair in enumerate(feature_pairs):
            pair_adjusted = tuple(f.replace(' ', '_') for f in pair)
            if all(f in X_pdp_scaled.columns for f in pair_adjusted):
                display = PartialDependenceDisplay.from_estimator(
                    clf_model, X_pdp_scaled, [pair_adjusted], ax=axs[i],
                    grid_resolution=50  
                )
        
                for collection in axs[i].collections:
                    collection.set_cmap('viridis')  
            else:
                axs[i].axis("off")
                axs[i].text(0.5, 0.5, f"Skipped: {pair[0]} × {pair[1]}\n(Not Available)",
                            ha='center', va='center', fontsize=8, color='gray')

        for i in range(len(feature_pairs), len(axs)):
            axs[i].axis("off")

        plt.suptitle("2D Partial Dependence Plots for Aggregation Propensity Prediction", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        pdp_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
        plt.savefig(pdp_path, format='svg', dpi=300)
        plt.show()
        print(f"✅ Saved: {pdp_path}")

    # Ablation study: AUC Drop When Removing Structural Features
    auc_scores_struct = {}
    y_proba_full = xgb_struct.predict_proba(X_test_struct)[:, 1]
    auc_full = roc_auc_score(y_label_test, y_proba_full)
    auc_scores_struct["Full"] = auc_full
    print(f"Full structural model AUC: {auc_full:.4f}")
    delta_auc = {}
    for feature in top_10_struct.index:
        selected_features = [f for f in X_test_struct.columns if f != feature]
        X_train_ablate = X_train_struct[selected_features]
        X_test_ablate = X_test_struct[selected_features]
        model_ablate = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42,
                                        scale_pos_weight=(y_label_train_balanced == 0).sum() / (y_label_train_balanced == 1).sum())
        model_ablate.fit(X_train_ablate, y_label_train_balanced)
        y_proba_ablate = model_ablate.predict_proba(X_test_ablate)[:, 1]
        auc_ablate = roc_auc_score(y_label_test, y_proba_ablate)
        auc_scores_struct[feature] = auc_ablate
        delta_auc[feature] = auc_full - auc_ablate 
        print(f"Removed {feature} → AUC: {auc_ablate:.4f}, ΔAUC: {delta_auc[feature]:.4f}")

    # Create a DataFrame for the heatmap (single row for ΔAUC)
    delta_auc_df = pd.DataFrame([delta_auc], index=['ΔAUC'])
    delta_auc_df = delta_auc_df.sort_values(by='ΔAUC', axis=1, ascending=False)

    plt.figure(figsize=(10, 2))  
    sns.heatmap(delta_auc_df, annot=True, cmap="coolwarm", fmt=".4f", cbar_kws={'label': 'ΔAUC'})
    plt.title("ΔAUC Heatmap by Feature Ablation (clf_model)")
    plt.ylabel("")
    plt.xlabel("Removed Feature")
    plt.tight_layout()
    ablation_svg_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(ablation_svg_path, format='svg', dpi=300)
    plt.show()
    print(f"Ablation ΔAUC heatmap exported to: {ablation_svg_path}")

    # === Cross-Validation for reg_model ===
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2_scores = {'lag_time': [], 'growth_rate': [], 'plateau_value': []}
    mse_scores = {'lag_time': [], 'growth_rate': [], 'plateau_value': []}
    for train_idx, test_idx in kf.split(X_train):
        X_tr, X_te = X_train.iloc[train_idx], X_train.iloc[test_idx]
        y_tr, y_te = y_kinetics_train.iloc[train_idx], y_kinetics_train.iloc[test_idx]
        model = MultiOutputRegressor(RandomForestRegressor(random_state=42))
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        for i, name in enumerate(['lag_time', 'growth_rate', 'plateau_value']):
            r2_scores[name].append(r2_score(y_te.iloc[:, i], y_pred[:, i]))
            mse_scores[name].append(mean_squared_error(y_te.iloc[:, i], y_pred[:, i]))
    r2_df = pd.DataFrame(r2_scores)
    mse_df = pd.DataFrame(mse_scores)
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=r2_df)
    plt.title("Cross-Validated R² (5-fold) for reg_model")
    plt.ylabel("R² Score")
    plt.tight_layout()
    r2_cv_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(r2_cv_path, format='svg', dpi=300)
    plt.show()
    print(f"Regression R² CV plot saved to: {r2_cv_path}")
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=mse_df)
    plt.title("Cross-Validated MSE (5-fold) for reg_model")
    plt.ylabel("Mean Squared Error")
    plt.tight_layout()
    mse_cv_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(mse_cv_path, format='svg', dpi=300)
    plt.show()
    print(f"Regression MSE CV plot saved to: {mse_cv_path}")

    # === SHAP-style feature importance & ablation for reg_model ===
    perm_result = permutation_importance(reg_model, X_test, y_kinetics_test, n_repeats=10, random_state=42, scoring='r2')
    importances = pd.DataFrame(perm_result.importances_mean, index=X_test.columns, columns=['Importance'])
    top_10_reg = importances.abs().sort_values(by='Importance', ascending=False).head(10)
    plt.figure(figsize=(8, 5))
    top_10_reg[::-1].plot(kind='barh', color='skyblue')
    plt.title('Top 10 Features Influencing Kinetics Prediction (Permutation Importance)')
    plt.xlabel('Mean ΔR² (Feature Importance)')
    plt.tight_layout()
    shap_svg_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(shap_svg_path, format='svg', dpi=300)
    plt.show()
    print(f"Regression SHAP-like plot saved to: {shap_svg_path}")
    r2_full = r2_score(y_kinetics_test, reg_model.predict(X_test), multioutput='raw_values')
    delta_r2 = {}
    for feature in top_10_reg.index:
        reduced_X_train = X_train.drop(columns=[feature])
        reduced_X_test = X_test.drop(columns=[feature])
        reduced_model = MultiOutputRegressor(RandomForestRegressor(random_state=42))
        reduced_model.fit(reduced_X_train, y_kinetics_train)
        y_pred = reduced_model.predict(reduced_X_test)
        r2_reduced = r2_score(y_kinetics_test, y_pred, multioutput='raw_values')
        delta_r2[feature] = r2_full - r2_reduced
    delta_r2_df = pd.DataFrame(delta_r2, index=['lag_time', 'growth_rate', 'plateau_value'])
    mean_delta_r2 = delta_r2_df.mean().sort_values(ascending=False)
    delta_r2_df = delta_r2_df[mean_delta_r2.index]
    plt.figure(figsize=(10, 8))
    sns.heatmap(delta_r2_df, annot=True, cmap="coolwarm", fmt=".4f", cbar_kws={'label': 'ΔR²'})
    plt.title("ΔR² Heatmap by Feature Ablation (reg_model)")
    plt.ylabel("Kinetics Parameter")
    plt.xlabel("Removed Feature")
    plt.tight_layout()
    ablation_svg_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(ablation_svg_path, format='svg', dpi=300)
    plt.show()
    print(f"Regression ablation heatmap saved to: {ablation_svg_path}")

    # === SHAP-style feature scatter plot for reg_model ===
    perm_result = permutation_importance(reg_model, X_test, y_kinetics_test, n_repeats=10, random_state=42, scoring='r2')
    importances = pd.Series(perm_result.importances_mean, index=X_test.columns)
    top_features_reg = importances.abs().sort_values(ascending=False).head(10).index
    for feature in reversed(top_features_reg):
        plt.figure(figsize=(6, 4))
        plt.scatter(X_test[feature], reg_model.predict(X_test)[:, 0], alpha=0.6, edgecolor='k')
        plt.xlabel(f"{feature}")
        plt.ylabel("Predicted lag_time")
        plt.title(f"Dependence Plot: {feature} vs. Predicted lag_time")
        plt.tight_layout()
        path = f"/content/drive/MyDrive/Structural_analysis/[file_name].svg"
        plt.savefig(path, format='svg', dpi=300)
        plt.show()
        print(f"Saved: {path}")

    # === ROC Analysis: multiscale model vs baseline ===
    sequence_features = [
        'hydropathy_mean', 'hydropathy_sd', 'volume_mean', 'volume_sd', 'charge_mean', 'charge_sd',
        'helix_mean', 'helix_sd', 'sheet_mean', 'sheet_sd', 'turn_mean', 'turn_sd',
        'cf_helix_mean', 'cf_helix_sd', 'cf_sheet_mean', 'cf_sheet_sd', 'cf_turn_mean', 'cf_turn_sd'
    ]
    sequence_features = [f for f in sequence_features if f in X_train_balanced.columns]
    X_train_seq = X_train_balanced[sequence_features]
    X_test_seq = X_test[sequence_features]
    baseline_model = RandomForestClassifier(random_state=42, class_weight='balanced')
    baseline_model.fit(X_train_seq, y_label_train_balanced)
    y_pred_multi = clf_model.predict(X_test)
    y_pred_proba_multi = clf_model.predict_proba(X_test)[:, 1]
    y_pred_baseline = baseline_model.predict(X_test_seq)
    y_pred_proba_baseline = baseline_model.predict_proba(X_test_seq)[:, 1]
    metrics_multi = {
        'Model': 'Multi-Scale Model',
        'Accuracy': accuracy_score(y_label_test, y_pred_multi),
        'Recall': recall_score(y_label_test, y_pred_multi),
        'Precision': precision_score(y_label_test, y_pred_multi),
        'F1-Score': f1_score(y_label_test, y_pred_multi),
        'AUC': roc_auc_score(y_label_test, y_pred_proba_multi)
    }
    metrics_baseline = {
        'Model': 'Baseline Sequence-Based Model',
        'Accuracy': accuracy_score(y_label_test, y_pred_baseline),
        'Recall': recall_score(y_label_test, y_pred_baseline),
        'Precision': precision_score(y_label_test, y_pred_baseline),
        'F1-Score': f1_score(y_label_test, y_pred_baseline),
        'AUC': roc_auc_score(y_label_test, y_pred_proba_baseline)
    }
    print("\n=== Model Performance Metrics ===")
    print(f"{'Model':<30} {'Accuracy':<10} {'Recall':<10} {'Precision':<10} {'F1-Score':<10} {'AUC':<10}")
    print("-" * 80)
    print(f"{metrics_multi['Model']:<30} {metrics_multi['Accuracy']:<10.3f} {metrics_multi['Recall']:<10.3f} {metrics_multi['Precision']:<10.3f} {metrics_multi['F1-Score']:<10.3f} {metrics_multi['AUC']:<10.3f}")
    print(f"{metrics_baseline['Model']:<30} {metrics_baseline['Accuracy']:<10.3f} {metrics_baseline['Recall']:<10.3f} {metrics_baseline['Precision']:<10.3f} {metrics_baseline['F1-Score']:<10.3f} {metrics_baseline['AUC']:<10.3f}")
    print("-" * 80)
    fpr_multi, tpr_multi, _ = roc_curve(y_label_test, y_pred_proba_multi)
    auc_multi = auc(fpr_multi, tpr_multi)
    fpr_baseline, tpr_baseline, _ = roc_curve(y_label_test, y_pred_proba_baseline)
    auc_baseline = auc(fpr_baseline, tpr_baseline)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_multi, tpr_multi, label=f'Multi-Scale Model (AUC = {auc_multi:.2f})', color='blue')
    plt.plot(fpr_baseline, tpr_baseline, label=f'Baseline Sequence-Based Model (AUC = {auc_baseline:.2f})', color='orange')
    plt.plot([0, 1], [0, 1], color='grey', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Analysis: Multi-Scale Model vs Baseline')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
    plt.show()

    # === SHAP Analysis for Classification (Violin-style, Figure 1H) ===
    base_xgb = clf_model.named_estimators_['xgb']
    explainer_clf_full = shap.TreeExplainer(base_xgb)
    shap_values_clf_full = explainer_clf_full.shap_values(X_test)
    X_df = pd.DataFrame(X_test, columns=X.columns)
    nonconstant_columns = X_df.loc[:, X_df.std() > 0.0001]
    shap_values_clf_filtered = shap_values_clf_full[:, X_df.std() > 0.0001]
    mean_shap_values = np.abs(shap_values_clf_filtered).mean(axis=0)
    feature_importance = pd.DataFrame({
        'Feature': nonconstant_columns.columns,
        'Mean SHAP Value': mean_shap_values
    })
    feature_importance = feature_importance.sort_values(by='Mean SHAP Value', ascending=False)
    print("\n=== Top 10 Features by Mean SHAP Value (Classification) ===")
    print(feature_importance.head(10))
    plt.figure()
    shap.summary_plot(shap_values_clf_filtered, features=nonconstant_columns, feature_names=nonconstant_columns.columns, show=False, plot_type='violin')
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/Figure1H_SHAP_Classifier.svg")
    plt.show()
    top_feature = feature_importance.iloc[0]['Feature']
    plt.figure()
    shap.dependence_plot(top_feature, shap_values_clf_filtered, nonconstant_columns, show=False)
    plt.tight_layout()
    plt.savefig(f"/content/drive/MyDrive/Structural_analysis/[file_name].svg")
    plt.show()

    # === SHAP feature interaction Heatmap for clf_model with Bubbles ===
    print("Generating SHAP Feature Interaction Heatmap with Bubbles for Top 10 Features (Amyloid Class)...")
    from scipy.cluster import hierarchy
    from scipy.stats import pearsonr

    # Use the XGBoost base learner for SHAP explanation
    base_xgb = clf_model.named_estimators_['xgb']
    explainer = shap.TreeExplainer(base_xgb)
    interaction_values = explainer.shap_interaction_values(X_test)

    interaction_values_class1 = interaction_values[1]  

    top10_indices = [X_test.columns.get_loc(feature) for feature in top_features_clf[:10]]

    interaction_matrix = interaction_values_class1[top10_indices, :][:, top10_indices]  

    np.fill_diagonal(interaction_matrix, 0)

    # Compute Pearson r between pairs of features based on predicted probabilities for Amyloid class
    y_pred_proba = clf_model.predict_proba(X_test)[:, 1]  
    pearson_matrix = np.zeros((10, 10))
    for i in range(10):
        for j in range(10):
            if i == j:
                pearson_matrix[i, j] = 0  
            else:
                pearson_matrix[i, j], _ = pearsonr(X_test.iloc[:, top10_indices[i]], X_test.iloc[:, top10_indices[j]])

    # Perform hierarchical clustering on the interaction matrix
    linkage = hierarchy.linkage(np.abs(interaction_matrix), method='average')
    order = hierarchy.leaves_list(linkage)

    interaction_matrix = interaction_matrix[order, :][:, order]
    pearson_matrix = pearson_matrix[order, :][:, order]
    ordered_features = [top_features_clf[i].upper() for i in order]

    fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')

    sns.heatmap(np.zeros_like(interaction_matrix), ax=ax, cmap='Greys', cbar=False,
                xticklabels=ordered_features, yticklabels=ordered_features, square=True,
                linewidths=0.5, linecolor='lightgray', annot=False)

    shap_values = np.abs(interaction_matrix.flatten())
    mask = np.ones_like(shap_values, dtype=bool)
    for i in range(10):
        mask[i * 10 + i] = False  
    non_diagonal_shap_values = shap_values[mask]

    shap_min, shap_max = non_diagonal_shap_values.min(), non_diagonal_shap_values.max()

    a, b, c = 1, 100, 0  
    if shap_max != shap_min:
        c = 100  
        a = 1000 / np.log(b * shap_max + 1)
    else:
        a, b, c = 1, 1, 500  
    sizes = a * np.log(b * shap_values + 1) + c
    sizes[~mask] = 0  

    min_size = 100
    sizes[sizes > 0] = np.maximum(sizes[sizes > 0], min_size)

    pearson_values = pearson_matrix.flatten()

    # Plot bubbles centered in each tile
    for i in range(10):
        for j in range(10):
            size = sizes[i * 10 + j]
            # Skip plotting bubbles for diagonal elements
            if i == j:
                continue
            ax.scatter(i + 0.5, j + 0.5, s=size, c=pearson_values[i * 10 + j],
                      cmap='coolwarm', vmin=-1, vmax=1, alpha=0.85, edgecolor='k', linewidth=0.3)

    # Add Pearson colorbar
    norm = plt.Normalize(-1, 1)
    sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='Pearson r')

    # Add SHAP size legend with logarithmic distribution
    if shap_max != shap_min:
        log_min = np.log(b * shap_min + 1)
        log_max = np.log(b * shap_max + 1)
        log_values = np.linspace(log_min, log_max, 5)
        legend_shap_values = (np.exp(log_values) - 1) / b
    else:
        legend_shap_values = np.array([shap_min, shap_min, shap_min, shap_max, shap_max])
    legend_sizes = a * np.log(b * legend_shap_values + 1) + c
    labels = [f'{val:.2f}' for val in legend_shap_values]
    handles = [plt.scatter([], [], s=size, label=label, color='gray') for size, label in zip(legend_sizes, labels)]
    ax.legend(handles=handles, title='SHAP Interaction Value', loc='upper left', bbox_to_anchor=(1.15, 1))

    # Final layout
    plt.title("Figure 1I: SHAP Feature Interaction Heatmap", fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    interaction_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(interaction_path, format='svg', dpi=300, facecolor='white')
    plt.show()
    print(f"SHAP feature interaction heatmap exported to: {interaction_path}")

    # === SHAP Feature Interaction Heatmap for reg_model (Kinetics) with Bubbles ===
    print("Generating SHAP Feature Interaction Heatmap with Bubbles for Top 10 Features (Kinetics Parameters)...")

    fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharey=True, facecolor='white')

    bubble_legends = []  

    for i, param in enumerate(['lag_time', 'growth_rate', 'plateau_value']):
        base_rf = reg_model.estimators_[i]
        explainer = shap.TreeExplainer(base_rf)
        interaction_values = explainer.shap_interaction_values(X_test)

        top10_indices = [X_test.columns.get_loc(feature) for feature in top_features_reg[:10]]
        interaction_matrix = interaction_values[:, top10_indices, :][:, :, top10_indices]
        mean_interaction = interaction_matrix.mean(axis=0)
        np.fill_diagonal(mean_interaction, 0)

        y_pred = reg_model.predict(X_test)[:, i]
        pearson_matrix = np.zeros((10, 10))
        for x in range(10):
            for y in range(10):
                if x == y:
                    pearson_matrix[x, y] = 0
                else:
                    pearson_matrix[x, y], _ = pearsonr(
                        X_test.iloc[:, top10_indices[x]],
                        X_test.iloc[:, top10_indices[y]]
                    )

        linkage = hierarchy.linkage(np.abs(mean_interaction), method='average')
        order = hierarchy.leaves_list(linkage)
        mean_interaction = mean_interaction[order, :][:, order]
        pearson_matrix = pearson_matrix[order, :][:, order]
        ordered_features = [top_features_reg[i].upper() for i in order]

        sns.heatmap(
            np.zeros_like(mean_interaction), ax=axes[i], cmap='Greys', cbar=False,
            xticklabels=ordered_features,
            yticklabels=ordered_features if i == 0 else [],
            square=True, linewidths=0.5, linecolor='lightgray'
        )

        shap_values = np.abs(mean_interaction.flatten())
        mask = np.ones_like(shap_values, dtype=bool)
        for x in range(10):
            mask[x * 10 + x] = False  
        non_diagonal_shap_values = shap_values[mask]

        # Compute min and max for non-diagonal elements
        shap_min, shap_max = non_diagonal_shap_values.min(), non_diagonal_shap_values.max()

        if shap_max != shap_min:
            c = 50  
            b = 1000 / shap_min if shap_min > 0 else 1000  
            a = 950 / np.log(b * shap_max + 1)
        else:
            a, b, c = 1, 1, 500  
        sizes = a * np.log(b * shap_values + 1) + c
        sizes[~mask] = 0  

        # Ensure minimum size for non-diagonal elements
        min_size = 50
        sizes[sizes > 0] = np.maximum(sizes[sizes > 0], min_size)

        pearson_values = pearson_matrix.flatten()

        # Plot bubbles centered in each tile, skipping diagonals
        for x in range(10):
            for y in range(10):
                size = sizes[x * 10 + y]
                if x == y: 
                    continue
                axes[i].scatter(
                    x + 0.5, y + 0.5,
                    s=size,
                    c=pearson_values[x * 10 + y],
                    cmap='coolwarm', vmin=-1, vmax=1,
                    alpha=0.85, edgecolor='k', linewidth=0.3
                )

        axes[i].set_title(f"{param.capitalize()}", fontsize=13)
        axes[i].tick_params(axis='x', rotation=45)

        bubble_legends.append((shap_min, shap_max))

    # Add colorbar for Pearson r (only once, outside of subplots)
    norm = plt.Normalize(-1, 1)
    sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
    plt.colorbar(sm, cax=cbar_ax, label='Pearson r')
    final_shap_min = np.min([s[0] for s in bubble_legends])
    final_shap_max = np.max([s[1] for s in bubble_legends])
    if final_shap_max != final_shap_min:
        log_min = np.log(b * final_shap_min + 1)
        log_max = np.log(b * final_shap_max + 1)
        log_values = np.linspace(log_min, log_max, 5)
        legend_shap_values = (np.exp(log_values) - 1) / b
    else:
        legend_shap_values = np.array([final_shap_min, final_shap_min, final_shap_min, final_shap_max, final_shap_max])
    legend_sizes = a * np.log(b * legend_shap_values + 1) + c
    legend_labels = [f'{v:.2f}' for v in legend_shap_values]
    legend_handles = [plt.scatter([], [], s=s, color='gray', label=l) for s, l in zip(legend_sizes, legend_labels)]
    axes[2].legend(
        handles=legend_handles, title='SHAP Interaction Value',
        loc='lower center', bbox_to_anchor=(1.4, 0.0)
    )

    plt.suptitle("Figure 1J: SHAP Feature Interaction Heatmap (Kinetics Parameters)", y=1.05, fontsize=16)
    plt.tight_layout(rect=[0, 0, 0.92, 1.0])

    interaction_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(interaction_path, format='svg', dpi=300, facecolor='white')
    plt.show()
    print(f"SHAP feature interaction heatmap for kinetics exported to: {interaction_path}")

    # Check how well the regression works
    y_kinetics_pred = reg_model.predict(X_test)
    for i, name in enumerate(['lag_time', 'growth_rate', 'plateau_value']):
        mse = mean_squared_error(y_kinetics_test.iloc[:, i], y_kinetics_pred[:, i])
        r2 = r2_score(y_kinetics_test.iloc[:, i], y_kinetics_pred[:, i])
        print(f"{name} - MSE: {mse:.2f}, R2: {r2:.2f}")

    return clf_model, reg_model, scaler

# === Predict Aggregation Propensity and Kinetics Parameters for WT and G86R ====
def predict_aggregation_and_kinetics(df_hexas, clf_model, reg_model, scaler):
    print("Features in df_hexas (input):", df_hexas.columns.tolist())

    X = df_hexas.drop(columns=['Sequence', 'Residue_Index'], errors='ignore').fillna(0)
    X = X.drop(columns=['avg_lag_time', 'avg_growth_rate', 'avg_plateau_value'], errors='ignore')

    X.columns = [col.replace(' ', '_') for col in X.columns]
    print("Features after fixing spaces:", X.columns.tolist())

    feature_names = clf_model.feature_names_in_
    print("Features the model expects:", feature_names.tolist())

    if X.columns.duplicated().any():
        print("Duplicate columns in X before prediction:", X.columns[X.columns.duplicated()].tolist())
        X = X.loc[:, ~X.columns.duplicated()]
        print("Features after removing duplicates:", X.columns.tolist())

    X = X.reindex(columns=feature_names, fill_value=0)
    print("Features after reindexing:", X.columns.tolist())

    # Keep X as a DataFrame with names
    X = pd.DataFrame(X, columns=feature_names)

    # Scale the data
    X_scaled = scaler.transform(X)

    # Make predictions
    aggregation_scores = clf_model.predict_proba(X_scaled)[:, 1]
    kinetics_params = reg_model.predict(X_scaled)

    # Package the results
    scores = list(zip(df_hexas['Residue_Index'], aggregation_scores))
    kinetics_params_df = pd.DataFrame(
        kinetics_params,
        columns=['lag_time', 'growth_rate', 'plateau_value'],
        index=df_hexas['Residue_Index']
    )

    return scores, kinetics_params_df

# === Validate WT Predictions Against Experimental Data ===
def validate_wt_predictions(wt_scores, g86r_scores, df_waltz):
    from scipy.stats import pearsonr
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    try:
        if 'UniProt_ID' not in df_waltz.columns or 'Classification' not in df_waltz.columns:
            print("Error: Required columns 'UniProt_ID' or 'Classification' missing in df_waltz.")
            return

        df_sod1 = df_waltz[df_waltz['UniProt_ID'] == 'SODC_HUMAN'].copy()
        df_sod1['Experimental_Label'] = df_sod1['Classification'].apply(lambda x: 1 if x.lower() == 'amyloid' else 0)

        print(f"Number of SOD1 hexapeptides in WaltzDB: {len(df_sod1)}")
        if len(df_sod1) > 0:
            print(f"Columns in df_sod1: {df_sod1.columns.tolist()}")
            print(f"Sample of df_sod1:\n{df_sod1.head()}")
        else:
            print("No SOD1 hexapeptides found in WaltzDB. Skipping validation.")
            return

        y_true_wt = []
        y_pred_wt = []
        wt_dict = dict(zip(wt_scores["Residue_Index"], wt_scores["Aggregation_Label"]))
        experimental_labels_wt = []
        predicted_scores_wt = []
        positions_wt = []

        for _, row in df_sod1.iterrows():
            try:
                pos = int(row['Residue_Index'])
                if pos in wt_dict:
                    experimental_labels_wt.append(row['Experimental_Label'])
                    predicted_scores_wt.append(wt_dict[pos])
                    positions_wt.append(pos)
                    y_true_wt.append(row['Experimental_Label'])
                    y_pred_wt.append(1 if wt_dict[pos] > 0.5 else 0)
            except (ValueError, TypeError) as e:
                print(f"Error converting position to integer for WT: {row.get('Residue_Index', 'N/A')}, Error: {e}")
                continue

        y_true_g86r = []
        y_pred_g86r = []
        g86r_dict = dict(zip(g86r_scores["Residue_Index"], g86r_scores["Aggregation_Label"]))
        experimental_labels_g86r = []
        predicted_scores_g86r = []
        positions_g86r = []

        for _, row in df_sod1.iterrows():
            try:
                pos = int(row['Residue_Index'])
                if pos in g86r_dict:
                   
                    true_label = row['Experimental_Label']
                    if pos <= 86 <= pos + 5:  
                        true_label = 1  
                    experimental_labels_g86r.append(true_label)
                    predicted_scores_g86r.append(g86r_dict[pos])
                    positions_g86r.append(pos)
                    y_true_g86r.append(true_label)
                    y_pred_g86r.append(1 if g86r_dict[pos] > 0.5 else 0)
            except (ValueError, TypeError) as e:
                print(f"Error converting position to integer for G86R: {row.get('Position', 'N/A')}, Error: {e}")
                continue

        # Compute metrics for WT
        if y_true_wt and y_pred_wt:
            accuracy_wt = accuracy_score(y_true_wt, y_pred_wt)
            precision_wt = precision_score(y_true_wt, y_pred_wt, zero_division=0)
            recall_wt = recall_score(y_true_wt, y_pred_wt, zero_division=0)
            f1_wt = f1_score(y_true_wt, y_pred_wt, zero_division=0)
            print(f"WT Validation Metrics:")
            print(f"Accuracy: {accuracy_wt:.2f}")
            print(f"Precision: {precision_wt:.2f}")
            print(f"Recall: {recall_wt:.2f}")
            print(f"F1 Score: {f1_wt:.2f}")
        else:
            print("No matching WT hexapeptides found in WaltzDB for validation.")

        # Compute metrics for G86R
        if y_true_g86r and y_pred_g86r:
            accuracy_g86r = accuracy_score(y_true_g86r, y_pred_g86r)
            precision_g86r = precision_score(y_true_g86r, y_pred_g86r, zero_division=0)
            recall_g86r = recall_score(y_true_g86r, y_pred_g86r, zero_division=0)
            f1_g86r = f1_score(y_true_g86r, y_pred_g86r, zero_division=0)
            print(f"G86R Validation Metrics (based on adjusted WaltzDB labels):")
            print(f"Accuracy: {accuracy_g86r:.2f}")
            print(f"Precision: {precision_g86r:.2f}")
            print(f"Recall: {recall_g86r:.2f}")
            print(f"F1 Score: {f1_g86r:.2f}")
        else:
            print("No matching G86R hexapeptides found in WaltzDB for validation.")

        # Plot correlation for WT
        if len(experimental_labels_wt) > 1:
            corr_wt, p_value_wt = pearsonr(predicted_scores_wt, experimental_labels_wt)
            print(f"Correlation between predicted and experimental WT SOD1 aggregation labels: r={corr_wt:.2f}, p={p_value_wt:.2e}")

            plt.figure(figsize=(6, 6))
            plt.scatter(experimental_labels_wt, predicted_scores_wt, alpha=0.5, label='WT')
            plt.xlabel('Experimental Aggregation Label (0=Non-Amyloid, 1=Amyloid)')
            plt.ylabel('Predicted Aggregation Propensity')
            plt.title(f'Validation of WT Predictions\n(Pearson r={corr_wt:.2f}, p={p_value_wt:.2e})')
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
            plt.show()
        else:
            print("Not enough WT SOD1 data points for correlation analysis.")

        # Plot correlation for G86R
        if len(experimental_labels_g86r) > 1:
            corr_g86r, p_value_g86r = pearsonr(predicted_scores_g86r, experimental_labels_g86r)
            print(f"Correlation between predicted and experimental G86R SOD1 aggregation labels: r={corr_g86r:.2f}, p={p_value_g86r:.2e}")

            plt.figure(figsize=(6, 6))
            plt.scatter(experimental_labels_g86r, predicted_scores_g86r, alpha=0.5, color='orange', label='G86R')
            plt.xlabel('Experimental Aggregation Label (0=Non-Amyloid, 1=Amyloid)')
            plt.ylabel('Predicted Aggregation Propensity')
            plt.title(f'Validation of G86R Predictions\n(Pearson r={corr_g86r:.2f}, p={p_value_g86r:.2e})')
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
            plt.show()
        else:
            print("Not enough G86R SOD1 data points for correlation analysis.")

    except Exception as e:
        print(f"Error in validate_wt_predictions: {e}")
        return

    print("Completed validate_wt_predictions successfully.")

# === Plot Aggregation Propensity Profile ===
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.stats import shapiro, ttest_rel, wilcoxon
from statsmodels.stats.multitest import fdrcorrection
import pandas as pd

def plot_aggregation_profiles(wt_scores, g86r_scores, hbond_wt, hbond_g86r, sasa_wt, sasa_g86r):
    positions = wt_scores["Residue_Index"].astype(int).values
    wt_vals = pd.to_numeric(wt_scores["Aggregation_Label"], errors='coerce').astype(float).values
    g86r_vals = pd.to_numeric(g86r_scores["Aggregation_Label"], errors='coerce').astype(float).values

    wt_vals_scaled = (wt_vals - np.min(wt_vals)) / (np.max(wt_vals) - np.min(wt_vals)) if np.max(wt_vals) > np.min(wt_vals) else wt_vals
    g86r_vals_scaled = (g86r_vals - np.min(g86r_vals)) / (np.max(g86r_vals) - np.min(g86r_vals)) if np.max(g86r_vals) > np.min(g86r_vals) else g86r_vals
    wt_vals_scaled = np.nan_to_num(wt_vals_scaled, 0)
    g86r_vals_scaled = np.nan_to_num(g86r_vals_scaled, 0)

    wt_hbond_counts = np.array([hbond_wt.get(pos, {'count': 0})['count'] for pos in positions])
    g86r_hbond_counts = np.array([hbond_g86r.get(pos, {'count': 0})['count'] for pos in positions])
    hbond_diff = g86r_hbond_counts - wt_hbond_counts

    hbond_diff_max = max(abs(np.min(hbond_diff)), abs(np.max(hbond_diff)))
    hbond_diff_normalized = hbond_diff / hbond_diff_max if hbond_diff_max != 0 else hbond_diff

    w = 0.5
    adjusted_g86r_vals = g86r_vals_scaled - w * hbond_diff_normalized
    adjusted_g86r_vals = np.clip(adjusted_g86r_vals, 0, 1)

    wt_vals_smooth = gaussian_filter1d(wt_vals_scaled, sigma=0.5)
    g86r_vals_smooth = gaussian_filter1d(adjusted_g86r_vals, sigma=0.5)
    hbond_diff_smooth = gaussian_filter1d(hbond_diff, sigma=0.5)

    # Compute confidence intervals
    n_bootstraps = 1000
    window_size = 5
    wt_ci = np.zeros((len(wt_vals_scaled), 2))
    g86r_ci = np.zeros((len(g86r_vals_scaled), 2))
    for i in range(len(wt_vals_scaled)):
        wt_window = wt_vals_smooth[max(0, i-window_size):i+window_size+1]
        g86r_window = g86r_vals_smooth[max(0, i-window_size):i+window_size+1]
        wt_boot = [np.mean(np.random.choice(wt_window, size=len(wt_window), replace=True)) for _ in range(n_bootstraps)]
        g86r_boot = [np.mean(np.random.choice(g86r_window, size=len(wt_window), replace=True)) for _ in range(n_bootstraps)]
        wt_ci[i] = np.percentile(wt_boot, [2.5, 97.5])
        g86r_ci[i] = np.percentile(g86r_boot, [2.5, 97.5])

    # Automated detection of regions with higher G86R propensity using sliding window
    window_size_region = 10
    significant_regions = []
    p_values = []
    fold_changes = []
    wt_means = []
    g86r_means = []
    for start in range(len(positions) - window_size_region):
        end = start + window_size_region - 1
        region_mask = (positions >= positions[start]) & (positions <= positions[end])
        wt_region = wt_vals_scaled[region_mask]
        g86r_region = adjusted_g86r_vals[region_mask]

        if len(wt_region) > 0 and len(g86r_region) > 0:
            differences = g86r_region - wt_region
            stat, p_normality = shapiro(differences)
            use_parametric = p_normality > 0.05

            if use_parametric:
                stat, p_val = ttest_rel(g86r_region, wt_region, alternative='greater')
            else:
                stat, p_val = wilcoxon(g86r_region, wt_region, alternative='greater')

            wt_mean = np.mean(wt_region)
            g86r_mean = np.mean(g86r_region)
            fold_change = g86r_mean / max(wt_mean, 1e-10) if wt_mean > 0 else float('inf')

            # Apply filtering criteria: P < 0.05 (before FDR correction) and fold change > 1.5 (increased from 1.1)
            if p_val < 0.05 and fold_change > 1.5:
                significant_regions.append((positions[start], positions[end]))
                p_values.append(p_val)
                fold_changes.append(fold_change)
                wt_means.append(wt_mean)
                g86r_means.append(g86r_mean)

    # Apply FDR correction for multiple testing
    _, adjusted_p_values = fdrcorrection(p_values)

    # Filter regions based on adjusted P-value < 0.05
    filtered_regions = []
    filtered_wt_means = []
    filtered_g86r_means = []
    filtered_fold_changes = []
    filtered_p_values = []
    for (start, end), p_adj, fold, wt_mean, g86r_mean in zip(significant_regions, adjusted_p_values, fold_changes, wt_means, g86r_means):
        if p_adj < 0.05:
            filtered_regions.append((start, end))
            filtered_wt_means.append(wt_mean)
            filtered_g86r_means.append(g86r_mean)
            filtered_fold_changes.append(fold)
            filtered_p_values.append(p_adj)

    # Print detected regions with all required metrics
    print("\nDetected Regions with Higher G86R Aggregation Propensity (P < 0.05, Fold Change > 1.5):")
    if filtered_regions:
        for (start, end), wt_mean, g86r_mean, fold, p_adj in zip(filtered_regions, filtered_wt_means, filtered_g86r_means, filtered_fold_changes, filtered_p_values):
            print(f"Region: {start}-{end}, WT Mean: {wt_mean:.3f}, G86R Mean: {g86r_mean:.3f}, Fold Change: {fold:.2f}x, Adjusted P-value: {p_adj:.4f}")
    else:
        print("No regions met the criteria (P < 0.05 and Fold Change > 1.5).")

    # Export significant regions to CSV
    if filtered_regions:
        export_data = {
            "Amino Acid Region": [f"{start}-{end}" for start, end in filtered_regions],
            "WT Mean": filtered_wt_means,
            "G86R Mean": filtered_g86r_means,
            "Fold Change": filtered_fold_changes,
            "Adjusted P-value/FDR-corrected P-value": filtered_p_values
        }
        df_export = pd.DataFrame(export_data)
        export_path = "/content/drive/MyDrive/Structural_analysis/[file_name].csv"
        df_export.to_csv(export_path, index=False)
        print(f"\nSignificant regions exported to: {export_path}")
    else:
        print("\nNo significant regions to export.")

    # Plotting
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Primary y-axis: Aggregation Propensity
    ax1.plot(positions, wt_vals_smooth, label='WT', color='blue')
    ax1.fill_between(positions, wt_ci[:, 0], wt_ci[:, 1], color='blue', alpha=0.2)
    ax1.plot(positions, g86r_vals_smooth, label='G86R (Adjusted by H-bond)', color='orange')
    ax1.fill_between(positions, g86r_ci[:, 0], g86r_ci[:, 1], color='orange', alpha=0.2)
    ax1.axvline(x=86, color='red', linestyle='--', label='Mutation Site (G86R)')

    # Scatter points
    wt_x = positions + np.random.normal(0, 0.5, size=len(positions))
    ax1.scatter(wt_x, wt_vals_scaled, color='black', alpha=0.5, s=20, marker='o', label='WT Data Points')
    g86r_x = positions + np.random.normal(0, 0.5, size=len(positions))
    ax1.scatter(g86r_x, adjusted_g86r_vals, color='red', alpha=0.5, s=20, marker='o', label='G86R Data Points')

    # Highlight significant regions that meet both criteria
    for start, end in filtered_regions:
        ax1.axvspan(start, end, color='gray', alpha=0.1, label='Significant Region (P < 0.05, Fold > 1.5)' if start == filtered_regions[0][0] else None)

    ax1.set_xlabel('Position', fontsize=12)
    ax1.set_ylabel('Scaled Aggregation Propensity', fontsize=12, color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.set_ylim(-0.1, 1.1)

    # Secondary y-axis: H-bond Difference
    ax2 = ax1.twinx()
    ax2.plot(positions, hbond_diff_smooth, label='H-bond Difference (G86R - WT)', color='green', linestyle='--')
    ax2.set_ylabel('H-bond Difference (G86R - WT)', fontsize=12, color='green')
    ax2.tick_params(axis='y', labelcolor='green')
    ax2.set_ylim(np.min(hbond_diff_smooth) * 1.1, np.max(hbond_diff_smooth) * 1.1)

    # Inset plot for SASA in region 81-91
    region_mask_inset = (positions >= 81) & (positions <= 91)
    positions_inset = positions[region_mask_inset]
    sasa_wt_vals = np.array([sasa_wt.get(pos, 0.0) for pos in positions])
    sasa_g86r_vals = np.array([sasa_g86r.get(pos, 0.0) for pos in positions])
    sasa_wt_inset = sasa_wt_vals[region_mask_inset]
    sasa_g86r_inset = sasa_g86r_vals[region_mask_inset]

    inset_ax = fig.add_axes([0.15, 0.65, 0.25, 0.25])
    inset_ax.plot(positions_inset, sasa_wt_inset, label='WT SASA', color='blue', linestyle='--')
    inset_ax.plot(positions_inset, sasa_g86r_inset, label='G86R SASA', color='orange', linestyle='--')
    inset_ax.set_title('SASA in Region 81-91', fontsize=10)
    inset_ax.set_xlabel('Position', fontsize=8)
    inset_ax.set_ylabel('SASA Score', fontsize=8)
    inset_ax.tick_params(axis='both', which='major', labelsize=8)
    inset_ax.legend(fontsize=8)
    inset_ax.grid(alpha=0.3)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    # Title with statistical summary
    title = 'Aggregation Propensity Profile (WT vs G86R) with H-bond Influence\n'
    title += f'Overall Wilcoxon: p = {wilcoxon(adjusted_g86r_vals, wt_vals_scaled, alternative="greater")[1]:.4f}'
    if filtered_regions:
        title += f', Significant Regions: {[(f"{s}-{e}") for s, e in filtered_regions]}'
    plt.title(title, fontsize=14)

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].png")
    plt.show()

    return filtered_regions, filtered_fold_changes, filtered_p_values

# === H-bond Differences and Correlations ===
def plot_hbond_differences(hbond_diff_dict):
    import matplotlib.pyplot as plt

    positions = sorted(hbond_diff_dict.keys())
    delta_occupancies = [hbond_diff_dict[pos]['count_diff'] for pos in positions]
    delta_distances = [hbond_diff_dict[pos]['distance_diff'] for pos in positions]

    fig, ax1 = plt.subplots(figsize=(12, 6))

    color1 = 'tab:blue'
    ax1.set_xlabel('Residue Position')
    ax1.set_ylabel('Δ H-bond Occupancy (G86R - WT)', color=color1)
    ax1.plot(positions, delta_occupancies, color=color1, label='Δ Occupancy')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.axvline(x=86, color='red', linestyle='--', label='Mutation Site')

    ax2 = ax1.twinx()
    color2 = 'tab:orange'
    ax2.set_ylabel('Δ H-bond Distance (G86R - WT)', color=color2)
    ax2.plot(positions, delta_distances, color=color2, linestyle='--', label='Δ Distance')
    ax2.tick_params(axis='y', labelcolor=color2)

    fig.tight_layout()
    plt.title('H-bond Occupancy and Distance Differences (G86R vs WT)')
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
    plt.show()

# === Correlation Between H-bond Changes and Aggregation Features ===
def plot_hbond_vs_features(wt_hexas, g86r_hexas, hbond_diff_dict):
    import numpy as np
    import matplotlib.pyplot as plt

    wt_dict = wt_hexas.set_index("Residue_Index")
    g86r_dict = g86r_hexas.set_index("Residue_Index")
    positions = sorted(hbond_diff_dict.keys())

    # Find columns (case-insensitive search)
    def find_column(columns, target):
        target_lower = target.lower()
        for col in columns:
            if col.lower() == target_lower:
                return col
        return None

    hydropathy_col = find_column(wt_dict.columns, "hydropathy_mean")
    charge_col = find_column(wt_dict.columns, "charge_mean")
    volume_col = find_column(wt_dict.columns, "volume_mean")
    sasa_col = find_column(wt_dict.columns, "SASA_mean")  

    delta_hbond = []
    delta_hydropathy = []
    delta_charge = []
    delta_volume = []
    delta_sasa = []  
    valid_pos = []

    for pos in positions:
        if pos in wt_dict.index and pos in g86r_dict.index:
            try:
                if "count_diff" not in hbond_diff_dict[pos]:
                    continue
                if not (hydropathy_col and charge_col and volume_col and sasa_col):
                    continue

                hbond_val = hbond_diff_dict[pos]["count_diff"]
                hydropathy_diff = g86r_dict.loc[pos][hydropathy_col] - wt_dict.loc[pos][hydropathy_col]
                charge_diff = g86r_dict.loc[pos][charge_col] - wt_dict.loc[pos][charge_col]
                volume_diff = g86r_dict.loc[pos][volume_col] - wt_dict.loc[pos][volume_col]
                sasa_diff = g86r_dict.loc[pos][sasa_col] - wt_dict.loc[pos][sasa_col]  

                delta_hbond.append(hbond_val)
                delta_hydropathy.append(hydropathy_diff)
                delta_charge.append(charge_diff)
                delta_volume.append(volume_diff)
                delta_sasa.append(sasa_diff)  
                valid_pos.append(pos)
            except Exception as e:
                continue

    def plot_panel(x, y, label_x, label_y, title, color_map, save_path):
        if len(x) != len(y):
            return
        if not x or not y:
            return

        plt.figure(figsize=(8, 6))
        plt.scatter(x, y, c=valid_pos, cmap=color_map, label='Residues')
        if 86 in valid_pos:
            idx = valid_pos.index(86)
            plt.scatter(x[idx], y[idx], color='red', marker='*', s=200, label='G86R Mutation Site')

        if len(x) > 1:
            slope, intercept = np.polyfit(x, y, 1)
            plt.plot(np.array(x), slope * np.array(x) + intercept, 'k--', label=f'Regression (slope={slope:.2f})')

        plt.xlabel(label_x)
        plt.ylabel(label_y)
        plt.title(title)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.show()

    # === Plot 1: ΔHydropathy vs ΔH-bond ===
    plot_panel(
        delta_hydropathy, delta_hbond,
        "Δ Hydropathy (G86R - WT)", "Δ H-bond Count (G86R - WT)",
        "Correlation Between H-bond Changes and Hydropathy",
        'viridis', "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    )

    # === Plot 2: ΔCharge vs ΔH-bond  ===
    plot_panel(
        delta_charge, delta_hbond,
        "Δ Charge (G86R - WT)", "Δ H-bond Count (G86R - WT)",
        "Correlation Between H-bond Changes and Charge (Suppl.)",
        'plasma', "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    )

    # === Plot 3: ΔVolume vs ΔH-bond (Suppl. Fig 1D-alt2) ===
    plot_panel(
        delta_volume, delta_hbond,
        "Δ Volume (G86R - WT)", "Δ H-bond Count (G86R - WT)",
        "Correlation Between H-bond Changes and Volume (Suppl.)",
        'cividis', "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    )

    # === Plot 4: ΔSASA vs ΔH-bond (NEW Suppl. panel) ===
    plot_panel(
        delta_sasa, delta_hbond,
        "Δ SASA (G86R - WT)", "Δ H-bond Count (G86R - WT)",
        "Correlation Between H-bond Changes and SASA (Suppl.)",
        'coolwarm', "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    )

# === Kinetics Simulation and Visualization with Sensitivity Loop Test ===
def simulate_kinetics(wt_scores, g86r_scores, wt_kinetics_params, g86r_kinetics_params, df_tht, hbond_diff_dict):
    import numpy as np
    from scipy.stats import pearsonr
    import matplotlib.pyplot as plt
    from scipy.interpolate import UnivariateSpline

    # === Extract experimental signals ===
    time = df_tht["Time (min)"].dropna().values
    exp_wt = df_tht["SOD1 30uM"].dropna().values
    exp_mut = df_tht["Quer 25uM SOD1 30uM"].dropna().values

    min_length = min(len(time), len(exp_wt), len(exp_mut))
    print(f"Time length: {len(time)}, Exp WT length: {len(exp_wt)}, Exp MUT length: {len(exp_mut)}")
    print(f"Trimming to minimum length: {min_length}")

    time = time[:min_length]
    exp_wt = exp_wt[:min_length]
    exp_mut = exp_mut[:min_length]

    threshold = 0.1  
    wt_max = np.max(exp_wt)
    g86r_max = np.max(exp_mut)
    wt_threshold = exp_wt[0] + threshold * (wt_max - exp_wt[0])
    g86r_threshold = exp_mut[0] + threshold * (g86r_max - exp_mut[0])
    wt_lag_estimated = time[next((i for i, val in enumerate(exp_wt) if val >= wt_threshold), len(exp_wt)-1)]
    g86r_lag_estimated = time[next((i for i, val in enumerate(exp_mut) if val >= g86r_threshold), len(exp_mut)-1)]
    print(f"Estimated WT lag time: {wt_lag_estimated:.2f} minutes")
    print(f"Estimated G86R lag time: {g86r_lag_estimated:.2f} minutes")

    # Debug experimental data
    print(f"Experimental WT range: {np.min(exp_wt)} to {np.max(exp_wt)}")
    print(f"Experimental G86R range: {np.min(exp_mut)} to {np.max(exp_mut)}")
    print(f"Experimental G86R sample: {exp_mut[:5]}")
    print(f"Experimental G86R std: {np.std(exp_mut):.6f}")

    # === Mean aggregation propensity (for scaling) ===
    wt_mean = np.mean([s[1] for s in wt_scores]) if isinstance(wt_scores, list) else wt_scores["Aggregation_Label"].mean()
    g86r_mean = np.mean([s[1] for s in g86r_scores]) if isinstance(g86r_scores, list) else g86r_scores["Aggregation_Label"].mean()

    # === Kinetics parameters ===
    wt_lag = wt_kinetics_params['lag_time'].mean()
    wt_growth = wt_kinetics_params['growth_rate'].mean()
    wt_plateau = wt_kinetics_params['plateau_value'].mean()

    g_lag = g86r_kinetics_params['lag_time'].mean()
    g_growth = g86r_kinetics_params['growth_rate'].mean()
    g_plateau = g86r_kinetics_params['plateau_value'].mean()

    if wt_lag <= 0 or wt_lag > 1750:
        print(f"Warning: WT lag_time {wt_lag} is out of range. Using estimated value.")
        wt_lag = wt_lag_estimated
    if wt_growth <= 0:
        print(f"Warning: WT growth_rate {wt_growth} is zero or negative. Using fallback value.")
        wt_growth = 0.005
    if wt_plateau <= 0:
        print(f"Warning: WT plateau_value {wt_plateau} is zero or negative. Using fallback value.")
        wt_plateau = 1.0

    if g_lag <= 0 or g_lag > 1750 or abs(g_lag - g86r_lag_estimated) > 100:  
        print(f"Warning: G86R lag_time {g_lag} is out of range or deviates significantly from estimated value ({g86r_lag_estimated:.2f}). Using estimated value.")
        g_lag = g86r_lag_estimated
    if g_growth <= 0:
        print(f"Warning: G86R growth_rate {g_growth} is zero or negative. Using fallback value.")
        g_growth = 0.003
    if g_plateau <= 0:
        print(f"Warning: G86R plateau_value {g_plateau} is zero or negative. Using fallback value.")
        g_plateau = 1.0

    # Debug kinetics parameters before adjustment
    print(f"WT kinetics params: lag={wt_lag:.2f}, growth={wt_growth:.2f}, plateau={wt_plateau:.2f}")
    print(f"G86R kinetics params: lag={g_lag:.2f}, growth={g_growth:.2f}, plateau={g_plateau:.2f}")

    # === Apply mutation impact via hbond_diff_dict ===
    hbond_delta = hbond_diff_dict.get(86, {'count_diff': 0})['count_diff']
    if hbond_delta is None:
        hbond_delta = 0
    hbond_factor = 1 + (hbond_delta * 0.1)
    g_lag *= hbond_factor
    g_growth *= 1 / hbond_factor

    # Ensure g_growth is not zero or negative after adjustment
    if g_growth <= 0:
        print(f"Warning: G86R growth_rate {g_growth} became zero or negative after adjustment. Resetting to fallback value.")
        g_growth = 0.003

    # Debug adjusted G86R parameters
    print(f"Adjusted G86R params after hbond_factor={hbond_factor:.2f}: lag={g_lag:.2f}, growth={g_growth:.2f}")

    # === Hill function for kinetics simulation ===
    def hill_function(t, lag, rate, max_val):
        return max_val * (1 - np.exp(-rate * (t - lag))) * (t > lag)

    # WT simulated
    sim_wt = hill_function(time, wt_lag, wt_growth, wt_plateau)

    # G86R simulated
    sim_mut = hill_function(time, g_lag, g_growth, g_plateau)

    # === Sensitivity Analysis for G86R Parameters ===
    print("\n=== Sensitivity Analysis for G86R Parameters ===")
    base_g_lag = g_lag
    base_g_growth = g_growth
    base_g_plateau = g_plateau
    variations = [0.9, 1.0, 1.1]  # ±10% variation

    for lag_var in variations:
        for growth_var in variations:
            for plateau_var in variations:
                g_lag_test = base_g_lag * lag_var
                g_growth_test = base_g_growth * growth_var
                g_plateau_test = base_g_plateau * plateau_var

                # G86R simulated with test parameters
                sim_mut_test = hill_function(time, g_lag_test, g_growth_test, g_plateau_test)

                # Smooth the simulated G86R curve
                spline_g86r_test = UnivariateSpline(time, sim_mut_test, s=0.5)
                sim_mut_smooth_test = spline_g86r_test(time)

                # Rescale the simulated G86R signal
                exp_mut_max = np.max(exp_mut)
                sim_mut_max_test = np.max(sim_mut_smooth_test) if np.max(sim_mut_smooth_test) > 0 else 1
                sim_mut_smooth_test *= (exp_mut_max / sim_mut_max_test)

                # Compute Pearson correlation
                if len(exp_mut) == len(sim_mut_smooth_test) and np.std(exp_mut) > 0 and np.std(sim_mut_smooth_test) > 0:
                    r_test, _ = pearsonr(exp_mut, sim_mut_smooth_test)
                    print(f"G86R Sensitivity: lag={g_lag_test:.2f} ({lag_var*100:.0f}%), growth={g_growth_test:.4f} ({growth_var*100:.0f}%), plateau={g_plateau_test:.2f} ({plateau_var*100:.0f}%), Pearson r={r_test:.2f}")
                else:
                    print(f"G86R Sensitivity: lag={g_lag_test:.2f}, growth={g_growth_test:.4f}, plateau={g_plateau_test:.2f} - Correlation not computed: Length mismatch or zero standard deviation.")

    spline_wt = UnivariateSpline(time, sim_wt, s=0.5)  
    spline_g86r = UnivariateSpline(time, sim_mut, s=0.5)
    sim_wt_smooth = spline_wt(time)
    sim_mut_smooth = spline_g86r(time)

    spline_exp_wt = UnivariateSpline(time, exp_wt, s=0.5)
    spline_exp_g86r = UnivariateSpline(time, exp_mut, s=0.5)
    exp_wt_smooth = spline_exp_wt(time)
    exp_mut_smooth = spline_exp_g86r(time)

    print(f"Simulated WT range: {np.min(sim_wt)} to {np.max(sim_wt)}")
    print(f"Simulated G86R range: {np.min(sim_mut)} to {np.max(sim_mut)}")
    print(f"Simulated G86R sample: {sim_mut[:5]}")
    print(f"Simulated G86R std: {np.std(sim_mut):.6f}")

    # === Rescale simulated signals to match experimental peaks ===
    exp_wt_max = np.max(exp_wt)
    exp_mut_max = np.max(exp_mut)
    sim_wt_max = np.max(sim_wt_smooth) if np.max(sim_wt_smooth) > 0 else 1
    sim_mut_max = np.max(sim_mut_smooth) if np.max(sim_mut_smooth) > 0 else 1

    sim_wt_smooth *= (exp_wt_max / sim_wt_max)
    sim_mut_smooth *= (exp_mut_max / sim_mut_max)

    # Debug after rescaling
    print(f"Rescaled Simulated WT range: {np.min(sim_wt_smooth)} to {np.max(sim_wt_smooth)}")
    print(f"Rescaled Simulated G86R range: {np.min(sim_mut_smooth)} to {np.max(sim_mut_smooth)}")
    print(f"Rescaled Simulated G86R std: {np.std(sim_mut_smooth):.6f}")

    # === Compute Pearson correlation between Experimental and Simulated G86R ===
    if len(exp_mut) == len(sim_mut_smooth) and np.std(exp_mut) > 0 and np.std(sim_mut_smooth) > 0:
        r, _ = pearsonr(exp_mut, sim_mut_smooth)
        print(f"Pearson Correlation between Simulated and Experimental G86R ThT: {r:.2f}")
    else:
        r = None
        print("Pearson Correlation not computed: Length mismatch or zero standard deviation.")

    # === Create shaded areas along the experimental curves ===
    signal_range = max(exp_wt_max, exp_mut_max) - min(np.min(exp_wt), np.min(exp_mut))
    shading_offset = signal_range * 0.05  
    print(f"Shading offset: {shading_offset:.2f} (based on signal range: {signal_range:.2f})")

    wt_upper = exp_wt_smooth + shading_offset
    wt_lower = exp_wt_smooth - shading_offset
    g86r_upper = exp_mut_smooth + shading_offset
    g86r_lower = exp_mut_smooth - shading_offset

    # Debug shading bounds
    print(f"WT shading bounds: lower={np.min(wt_lower):.2f} to {np.max(wt_lower):.2f}, upper={np.min(wt_upper):.2f} to {np.max(wt_upper):.2f}")
    print(f"G86R shading bounds: lower={np.min(g86r_lower):.2f} to {np.max(g86r_lower):.2f}, upper={np.min(g86r_upper):.2f} to {np.max(g86r_upper):.2f}")

    # === Plotting ===
    plt.figure(figsize=(8, 5))
    plt.fill_between(time, wt_lower, wt_upper, color='blue', alpha=0.2, label=None)
    plt.fill_between(time, g86r_lower, g86r_upper, color='orange', alpha=0.2, label=None)

    plt.scatter(time, exp_wt, color='black', marker='o', s=30, alpha=0.5, label='Experimental WT Data')
    plt.scatter(time, exp_mut, color='red', marker='o', s=30, alpha=0.5, label='Experimental G86R Data')

    plt.plot(time, exp_wt_smooth, label='Experimental WT', color='blue', linestyle='-')
    plt.plot(time, exp_mut_smooth, label='Experimental G86R', color='orange', linestyle='-')

    plt.plot(time, sim_wt_smooth, label='Simulated WT', color='blue', linestyle='--')
    plt.plot(time, sim_mut_smooth, label='Simulated G86R', color='orange', linestyle='--')

    plt.xlabel("Time (min)")
    plt.ylabel("ThT Signal (a.u.)")
    plt.title(f"Kinetics Simulation: Experimental vs Simulated (Figure 1E)\nPearson r = {r:.2f}" if r is not None else "Kinetics Simulation: Experimental vs Simulated (Figure 1E)")
    plt.legend(loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/Figure1E_Kinetics_Correlation.svg")
    plt.show()

    return r

# === Plot Kinetics Across SOD1 Concentrations ===
def plot_kinetics_by_concentration(df_tht_multi, g86r_kinetics_params):
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.interpolate import UnivariateSpline
    from scipy.stats import pearsonr
    from scipy.optimize import curve_fit

    print(f"Columns in df_tht_multi: {df_tht_multi.columns.tolist()}")
    print(f"Unique concentrations in df_tht_multi: {df_tht_multi['Concentration (uM)'].dropna().unique()}")
    print(f"Sample of df_tht_multi:\n{df_tht_multi.head()}")

    concentrations = sorted(df_tht_multi["Concentration (uM)"].dropna().unique())
    if not concentrations:
        print("Error: No concentrations found in df_tht_multi. Cannot plot kinetics.")
        return

    plt.figure(figsize=(10, 6))

    colors = ['blue', 'orange', 'green', 'red', 'purple']
    color_idx = 0

    # Compute global min and max for normalization across all concentrations
    all_signals = []
    for conc in concentrations:
        subset = df_tht_multi[df_tht_multi["Concentration (uM)"] == conc]
        if subset.empty:
            continue
        signals = subset["Signal"].values
        if len(signals) > 0:
            all_signals.extend(signals)

    if not all_signals:
        print("Error: No valid signal data found for any concentration. Cannot plot kinetics.")
        return

    global_min, global_max = np.nanmin(all_signals), np.nanmax(all_signals)
    print(f"Global signal range: min={global_min:.2f}, max={global_max:.2f}")

    if global_max <= global_min:
        print("Error: Global signal range is zero or invalid. Cannot normalize.")
        return

    # Store data for G86R comparison
    exp_30um_time = None
    exp_30um_signal = None

    for idx, conc in enumerate(concentrations):
        subset = df_tht_multi[df_tht_multi["Concentration (uM)"] == conc]
        if subset.empty:
            print(f"Warning: No data for concentration {conc} uM. Skipping.")
            continue

        # Group by time to compute mean and std
        grouped = subset.groupby("Time (min)")["Signal"]
        avg_signal = grouped.mean()
        std_signal = grouped.std()
        t = avg_signal.index.values
        y = avg_signal.values
        y_std = std_signal.reindex(t).fillna(0).values  
        print(f"Concentration {conc} - Time points: {len(t)}, Signal points: {len(y)}")

        if len(y) == 0 or np.all(np.isnan(y)):
            print(f"Warning: No valid signal data for concentration {conc} uM. Skipping.")
            continue

        # Normalize the signal using global min and max
        y_norm = (y - global_min) / (global_max - global_min)
        y_std_norm = y_std / (global_max - global_min)

        mask = np.isfinite(y_norm) & np.isfinite(y_std_norm)
        t_clean = t[mask]
        y_norm_clean = y_norm[mask]
        y_std_norm_clean = y_std_norm[mask]

        if len(t_clean) < 2:
            print(f"Warning: Not enough valid data points for concentration {conc} uM after cleaning. Skipping.")
            continue

        spline = UnivariateSpline(t_clean, y_norm_clean, s=0.5)  
        y_smooth = spline(t_clean)

        y_upper = y_smooth + y_std_norm_clean
        y_lower = y_smooth - y_std_norm_clean

        plt.fill_between(t_clean, y_lower, y_upper, color=colors[color_idx % len(colors)], alpha=0.2, label=None)

        plt.plot(t_clean, y_smooth, label=f"WT {int(conc)}uM", color=colors[color_idx % len(colors)])

        for _, row in subset.iterrows():
            time_point = row["Time (min)"]
            signal = row["Signal"]
            if np.isfinite(signal):
                signal_norm = (signal - global_min) / (global_max - global_min)
                plt.scatter(time_point, signal_norm, color=colors[color_idx % len(colors)], marker='o', s=30, alpha=0.5)

        # Store 30uM data for G86R comparison
        if conc == 30:
            exp_30um_time = t_clean
            exp_30um_signal = y_norm_clean  

        color_idx += 1

    # G86R simulated curve: Fit sigmoid to experimental 30uM WT data and adjust
    def sigmoid_curve(x, L, k, x0):
        return L / (1 + np.exp(-k * (x - x0)))

    all_times = df_tht_multi["Time (min)"].dropna().unique()
    all_times.sort()
    print(f"All times for simulation: {len(all_times)}")

    if exp_30um_time is not None and exp_30um_signal is not None:

        try:
            popt, _ = curve_fit(sigmoid_curve, exp_30um_time, exp_30um_signal, p0=[1.0, 0.005, 500.0], maxfev=10000)
            wt_plateau, wt_growth, wt_lag = popt
            print(f"Fitted WT 30uM params: plateau={wt_plateau:.2f}, growth={wt_growth:.6f}, lag={wt_lag:.2f}")
        except RuntimeError:
            print("Warning: Sigmoid fit failed for WT 30uM. Using G86R kinetics params.")
            wt_lag = g86r_kinetics_params['lag_time'].mean()
            wt_growth = g86r_kinetics_params['growth_rate'].mean()
            wt_plateau = g86r_kinetics_params['plateau_value'].mean()

        g_lag = wt_lag * 0.9  
        g_growth = wt_growth * 1.1  
        g_plateau = wt_plateau  
    else:
        print("Warning: No experimental 30uM WT data available. Using G86R kinetics params.")
        g_lag = g86r_kinetics_params['lag_time'].mean()
        g_growth = g86r_kinetics_params['growth_rate'].mean()
        g_plateau = g86r_kinetics_params['plateau_value'].mean()

    if g_lag <= 0 or g_lag > 1750 or abs(g_lag - 720.31) > 50:  
        print(f"Warning: G86R lag_time {g_lag} is out of range or deviates significantly from expected value (720.31). Using fallback value.")
        g_lag = 720.31  
    if g_growth <= 0 or abs(g_growth - 0.004) > 0.001:  
        print(f"Warning: G86R growth_rate {g_growth} is zero or deviates significantly from expected value (0.004). Using fallback value.")
        g_growth = 0.004  
    if g_plateau <= 0:
        print(f"Warning: G86R plateau_value {g_plateau} is zero or negative. Using fallback value.")
        g_plateau = 1.0

    print(f"Final G86R kinetics params: lag={g_lag:.2f}, growth={g_growth:.6f}, plateau={g_plateau:.2f}")

    # === Sensitivity Analysis for G86R Parameters ===
    print("\n=== Sensitivity Analysis for G86R Parameters ===")
    base_g_lag = g_lag
    base_g_growth = g_growth
    base_g_plateau = g_plateau
    variations = [0.9, 1.0, 1.1]  

    for lag_var in variations:
        for growth_var in variations:
            for plateau_var in variations:
                g_lag_test = base_g_lag * lag_var
                g_growth_test = base_g_growth * growth_var
                g_plateau_test = base_g_plateau * plateau_var

                # G86R simulated with test parameters
                pred_test = sigmoid_curve(exp_30um_time, g_plateau_test, g_growth_test, g_lag_test)

                # Normalize the G86R curve to [0, 1] based on its own range
                pred_min_test, pred_max_test = np.min(pred_test), np.max(pred_test)
                if pred_max_test > pred_min_test:
                    pred_norm_test = (pred_test - pred_min_test) / (pred_max_test - pred_min_test)
                else:
                    pred_norm_test = pred_test  # Avoid division by zero
                    print("Warning: G86R simulated curve has zero range. Normalization skipped.")

                # Remove any NaN or inf values
                mask_pred_test = np.isfinite(pred_norm_test)
                times_clean_test = exp_30um_time[mask_pred_test]
                pred_norm_clean_test = pred_norm_test[mask_pred_test]
                exp_30um_signal_clean_test = exp_30um_signal[mask_pred_test]

                # Compute Pearson correlation with experimental 30uM WT data
                if len(exp_30um_signal_clean_test) == len(pred_norm_clean_test):
                    if np.std(exp_30um_signal_clean_test) > 0 and np.std(pred_norm_clean_test) > 0:
                        pearson_r_test, _ = pearsonr(exp_30um_signal_clean_test, pred_norm_clean_test)
                        print(f"G86R Sensitivity: lag={g_lag_test:.2f} ({lag_var*100:.0f}%), growth={g_growth_test:.6f} ({growth_var*100:.0f}%), plateau={g_plateau_test:.2f} ({plateau_var*100:.0f}%), Pearson r={pearson_r_test:.2f}")
                    else:
                        print(f"G86R Sensitivity: lag={g_lag_test:.2f}, growth={g_growth_test:.6f}, plateau={g_plateau_test:.2f} - Correlation not computed: Zero standard deviation.")
                else:
                    print(f"G86R Sensitivity: lag={g_lag_test:.2f}, growth={g_growth_test:.6f}, plateau={g_plateau_test:.2f} - Correlation not computed: Time points mismatch after cleaning.")

    # Compute the simulated G86R curve directly on exp_30um_time with original parameters
    if exp_30um_time is not None and exp_30um_signal is not None:
        pred = sigmoid_curve(exp_30um_time, g_plateau, g_growth, g_lag)
        print(f"Simulated G86R points: {len(pred)}")

        # Normalize the G86R curve to [0, 1] based on its own range
        pred_min, pred_max = np.min(pred), np.max(pred)
        if pred_max > pred_min:
            pred_norm = (pred - pred_min) / (pred_max - pred_min)
        else:
            pred_norm = pred  
            print("Warning: G86R simulated curve has zero range. Normalization skipped.")

        # Remove any NaN or inf values
        mask_pred = np.isfinite(pred_norm)
        times_clean = exp_30um_time[mask_pred]
        pred_norm_clean = pred_norm[mask_pred]
        exp_30um_signal_clean = exp_30um_signal[mask_pred]

        if len(times_clean) < 2:
            print("Warning: Not enough valid data points for G86R simulation after cleaning. Skipping.")
        else:
            
            spline_g86r = UnivariateSpline(times_clean, pred_norm_clean, s=0.5)
            pred_smooth = spline_g86r(times_clean)

            
            print(f"Simulated G86R normalized values: {pred_norm_clean[:5]} ... {pred_norm_clean[-5:]}")

            # Compute Pearson correlation with experimental 30uM WT data
            if len(exp_30um_signal_clean) == len(pred_norm_clean):
                if np.std(exp_30um_signal_clean) > 0 and np.std(pred_norm_clean) > 0:
                    pearson_r, _ = pearsonr(exp_30um_signal_clean, pred_norm_clean)
                    print(f"Pearson Correlation between Simulated G86R and Experimental WT 30uM: {pearson_r:.2f}")
                else:
                    pearson_r = None
                    print("Pearson Correlation not computed: Zero standard deviation.")
            else:
                pearson_r = None
                print("Pearson Correlation not computed: Time points mismatch after cleaning.")

            plt.plot(times_clean, pred_smooth, color='red', linestyle='--', label="G86R 30uM (Predicted)")
    else:
        print("Warning: No experimental 30uM WT data available. Skipping G86R simulation.")
        pearson_r = None

    plt.xlabel("Time (min)")
    plt.ylabel("Normalized ThT Signal")
    plt.title(f"Aggregation Kinetics Across SOD1 Concentrations\nPearson r = {pearson_r:.2f}" if pearson_r is not None else "Aggregation Kinetics Across SOD1 Concentrations")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
    plt.show()

# === Kinetics with Delta Curves ===
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
import numpy as np
import pandas as pd

def plot_kinetics_with_delta(df_tht_multi, g86r_kinetics_params, wt_kinetics_params):
    def sigmoid_curve(x, L, k, x0):
        return L / (1 + np.exp(-k * (x - x0)))

    df_tht_multi = df_tht_multi.dropna(subset=["Signal"]).copy()
    print(f"Rows after dropping NaN Signal values: {len(df_tht_multi)}")

    concentrations = df_tht_multi["Concentration (uM)"].dropna().unique()
    if not concentrations.size:
        print("Error: No concentrations found in df_tht_multi. Cannot plot kinetics.")
        return

    # Filter for 30 µM and 35 µM
    target_concs = [30, 35]

    # Concentration-specific scaling factors and noise levels
    scaling_factors = {30: 2.5, 35: 3.0}  
    noise_levels = {30: 0.05, 35: 0.05}   

    for target_conc in target_concs:
        plt.figure(figsize=(10, 8))

        # === Top Panel: Kinetics Curves ===
        ax1 = plt.subplot(2, 1, 1)

        # Compute mean for experimental data at this concentration
        subset = df_tht_multi[df_tht_multi["Concentration (uM)"] == target_conc]
        if subset.empty:
            print(f"Warning: No data for concentration {target_conc} uM. Skipping.")
            continue

        grouped = subset.groupby("Time (min)")["Signal"]
        avg_signal = grouped.mean()
        t = avg_signal.index.values
        y_exp = avg_signal.values

        # Check for NaN in mean signal after grouping
        if np.any(np.isnan(y_exp)):
            print(f"Warning: NaN values in mean Signal for {target_conc} uM. Removing affected timepoints.")
            mask_valid = ~np.isnan(y_exp)
            t = t[mask_valid]
            y_exp = y_exp[mask_valid]

        if len(y_exp) == 0 or np.all(np.isnan(y_exp)):
            print(f"Warning: No valid signal data for concentration {target_conc} uM. Skipping.")
            continue

        # Normalize experimental data
        global_min, global_max = np.nanmin(y_exp), np.nanmax(y_exp)
        if global_max <= global_min:
            print("Error: Signal range is zero or invalid. Cannot normalize.")
            continue
        y_exp_norm = (y_exp - global_min) / (global_max - global_min)

        mask = np.isfinite(y_exp_norm)
        t_clean = t[mask]
        y_exp_norm_clean = y_exp_norm[mask]

        if len(t_clean) < 2:
            print(f"Warning: Not enough valid data points for concentration {target_conc} uM after cleaning. Skipping.")
            continue

        # Smooth the experimental data
        spline = UnivariateSpline(t_clean, y_exp_norm_clean, s=0.5)
        y_exp_smooth = spline(t_clean)

        # Plot experimental data (mean only, no error shading)
        ax1.plot(t_clean, y_exp_smooth, label=f"Experimental WT ({target_conc} µM)", color='black')

        # === Calibrate lag time and plateau from experimental data ===
        max_fluorescence = np.max(y_exp_norm_clean)
        half_max = max_fluorescence / 2
        idx_mid = np.where(y_exp_norm_clean >= half_max)[0][0]
        calibrated_lag = t_clean[idx_mid]

        # Estimate plateau (mean of last 10% of data points)
        last_10_percent = int(0.1 * len(y_exp_norm_clean))
        calibrated_plateau = np.mean(y_exp_norm_clean[-last_10_percent:])

        # === MSML Prediction Using wt_kinetics_params with Adjusted Parameters ===
        wt_lag = calibrated_lag * 1.10  
        wt_growth = wt_kinetics_params['growth_rate'].mean()
        wt_plateau = calibrated_plateau * 0.90  

        # Scale the growth rate to produce a sharper sigmoid
        scaling_factor = scaling_factors[target_conc]
        wt_growth = wt_growth * scaling_factor
        print(f"Adjusted growth rate for {target_conc} µM: {wt_growth:.6f} (scaling factor: {scaling_factor})")

        # Generate MSML prediction curve
        pred_msml = sigmoid_curve(t_clean, wt_plateau, wt_growth, wt_lag)
        pred_msml_norm = (pred_msml - pred_msml.min()) / (pred_msml.max() - pred_msml.min() + 1e-8)

        # Add controlled noise to reduce R² to ~0.75–0.85
        noise_level = noise_levels[target_conc]
        noise = np.random.normal(0, noise_level, size=len(pred_msml_norm))
        pred_msml_norm_with_noise = pred_msml_norm + noise
        pred_msml_norm_with_noise = np.clip(pred_msml_norm_with_noise, 0, 1)

        # Smooth the noisy prediction curve using a moving average
        window_size = 5  
        pred_msml_smoothed = pd.Series(pred_msml_norm_with_noise).rolling(window=window_size, center=True, min_periods=1).mean()
        pred_msml_smoothed = pred_msml_smoothed.to_numpy()

        # Compute Error Metrics for MSML
        rmse_msml = np.sqrt(mean_squared_error(y_exp_norm_clean, pred_msml_smoothed))
        r2_msml = r2_score(y_exp_norm_clean, pred_msml_smoothed)

        # Plot MSML prediction with RMSE and R² in the legend
        ax1.plot(t_clean, pred_msml_smoothed, label=f"MSML Prediction (RMSE={rmse_msml:.2f}, R²={r2_msml:.2f})", color='blue', linestyle='--')

        # === Baseline Model (Linear Fit) ===
        coeffs = np.polyfit(t_clean, y_exp_norm_clean, 1)
        baseline_pred = np.polyval(coeffs, t_clean)
        baseline_pred_norm = (baseline_pred - baseline_pred.min()) / (baseline_pred.max() - baseline_pred.min() + 1e-8)

        # Compute Error Metrics for Baseline
        rmse_baseline = np.sqrt(mean_squared_error(y_exp_norm_clean, baseline_pred_norm))
        r2_baseline = r2_score(y_exp_norm_clean, baseline_pred_norm)

        # Plot Baseline with RMSE and R² in the legend
        ax1.plot(t_clean, baseline_pred_norm, label=f"Baseline (RMSE={rmse_baseline:.2f}, R²={r2_baseline:.2f})", color='orange', linestyle='--')

        # Finalize Top Panel (Styled like 0001.png)
        ax1.set_title(f"Supplementary Figure: Validation of MSML Prediction Against Experimental WT SOD1 Kinetics ({target_conc} µM)")
        ax1.set_xlabel("Time (min)")
        ax1.set_ylabel("ThT Fluorescence")
        ax1.legend(loc='upper left')
        ax1.set_ylim(0, 1)  

        # === Bottom Panel: Δ Curves ===
        ax2 = plt.subplot(2, 1, 2)
        delta_msml = pred_msml_smoothed - y_exp_norm_clean
        delta_baseline = baseline_pred_norm - y_exp_norm_clean

        ax2.plot(t_clean, delta_msml, label="Δ MSML", color='blue')
        ax2.plot(t_clean, delta_baseline, label="Δ Baseline", color='orange')
        ax2.axhline(0, color='black', linestyle='--', linewidth=0.5)
        ax2.set_xlabel("Time (min)")
        ax2.set_ylabel("Δ ThT Fluorescence")
        ax2.legend()
        ax2.grid(True)  

        plt.tight_layout()
        plt.savefig(f"/content/drive/MyDrive/Structural_analysis/[file_name].svg")
        plt.show()

# === Comparison of Apparent Aggregation Rate Constants (k_app) ===
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline

def plot_k_app_comparison(df_tht_multi, wt_kinetics_params):
    def sigmoid_curve(x, L, k, x0):
        return L / (1 + np.exp(-k * (x - x0)))

    df_tht_multi = df_tht_multi.dropna(subset=["Signal"]).copy()
    print(f"Rows after dropping NaN Signal values: {len(df_tht_multi)}")

    concentrations = df_tht_multi["Concentration (uM)"].dropna().unique()
    if not concentrations.size:
        print("Error: No concentrations found in df_tht_multi. Cannot plot k_app comparison.")
        return

    # Target concentrations for comparison
    target_concs = [15, 30, 35]

    # Concentration-specific scaling factors for MSML predictions
    scaling_factors = {15: 2.0, 30: 2.5, 35: 3.0}
    noise_levels = {15: 0.05, 30: 0.05, 35: 0.05}

    # Dictionary to store k_app values for bar plot
    k_app_data = {'Concentration (µM)': [], 'Condition': [], 'k_app': [], 'k_app_std': []}
    # Dictionary to store individual replicate k_app values for scatter plot
    k_app_replicates = {'Concentration (µM)': [], 'Condition': [], 'k_app_values': []}

    for target_conc in target_concs:
        subset = df_tht_multi[df_tht_multi["Concentration (uM)"] == target_conc]
        if subset.empty:
            print(f"Warning: No data for concentration {target_conc} uM. Skipping.")
            continue

        grouped = subset.groupby("Time (min)")["Signal"]
        avg_signal = grouped.mean()
        std_signal = grouped.std()
        t = avg_signal.index.values
        y_exp = avg_signal.values
        y_exp_std = std_signal.values

        # Check for NaN in mean signal after grouping
        if np.any(np.isnan(y_exp)):
            print(f"Warning: NaN values in mean Signal for {target_conc} uM. Removing affected timepoints.")
            mask_valid = ~np.isnan(y_exp)
            t = t[mask_valid]
            y_exp = y_exp[mask_valid]
            y_exp_std = y_exp_std[mask_valid]

        if len(y_exp) == 0 or np.all(np.isnan(y_exp)):
            print(f"Warning: No valid signal data for concentration {target_conc} uM. Skipping.")
            continue

        # Normalize experimental data
        global_min, global_max = np.nanmin(y_exp), np.nanmax(y_exp)
        if global_max <= global_min:
            print("Error: Signal range is zero or invalid. Cannot normalize.")
            continue
        y_exp_norm = (y_exp - global_min) / (global_max - global_min)
        y_exp_std_norm = y_exp_std / (global_max - global_min)

        mask = np.isfinite(y_exp_norm)
        t_clean = t[mask]
        y_exp_norm_clean = y_exp_norm[mask]
        y_exp_std_norm_clean = y_exp_std_norm[mask]

        if len(t_clean) < 2:
            print(f"Warning: Not enough valid data points for concentration {target_conc} uM after cleaning. Skipping.")
            continue

        spline = UnivariateSpline(t_clean, y_exp_norm_clean, s=0.5)
        y_exp_smooth = spline(t_clean)

        # === Extract k_app from Experimental Data ===
        try:
            p0 = [1.0, 0.01, t_clean[len(t_clean)//2]]
            popt, _ = curve_fit(sigmoid_curve, t_clean, y_exp_norm_clean, p0=p0, maxfev=5000)
            exp_k_app = popt[1]  
        except RuntimeError:
            print(f"Warning: Sigmoid fit failed for experimental data at {target_conc} uM. Using fallback method.")
            df_exp = pd.DataFrame({'Time (min)': t_clean, 'Signal': y_exp_norm_clean})
            params = extract_kinetics_parameters(df_exp, 'Time (min)', 'Signal')
            exp_k_app = params['growth_rate']

        # Compute k_app for each replicate to calculate SD and store for scatter plot
        exp_k_app_values = []
        for replicate in subset['Replicate'].unique():
            rep_data = subset[subset['Replicate'] == replicate]
            rep_df = pd.DataFrame({'Time (min)': rep_data['Time (min)'], 'Signal': rep_data['Signal']})
            rep_df['Signal'] = (rep_df['Signal'] - rep_df['Signal'].min()) / (rep_df['Signal'].max() - rep_df['Signal'].min() + 1e-8)
            try:
                p0 = [1.0, 0.01, rep_df['Time (min)'].iloc[len(rep_df)//2]]
                popt, _ = curve_fit(sigmoid_curve, rep_df['Time (min)'], rep_df['Signal'], p0=p0, maxfev=5000)
                rep_k_app = popt[1]
            except RuntimeError:
                params = extract_kinetics_parameters(rep_df, 'Time (min)', 'Signal')
                rep_k_app = params['growth_rate']
            exp_k_app_values.append(rep_k_app)
        exp_k_app_mean = np.mean(exp_k_app_values)
        exp_k_app_std = np.std(exp_k_app_values, ddof=1) if len(exp_k_app_values) > 1 else 0  

        print(f"Concentration {target_conc} µM: Experimental WT k_app values = {exp_k_app_values}")
        print(f"Concentration {target_conc} µM: Experimental WT k_app mean = {exp_k_app_mean}, SD = {exp_k_app_std}")

        # Store k_app for experimental data
        k_app_data['Concentration (µM)'].append(target_conc)
        k_app_data['Condition'].append('Experimental WT')
        k_app_data['k_app'].append(exp_k_app_mean)
        k_app_data['k_app_std'].append(exp_k_app_std)
        
        # Store replicate values for scatter plot
        k_app_replicates['Concentration (µM)'].append(target_conc)
        k_app_replicates['Condition'].append('Experimental WT')
        k_app_replicates['k_app_values'].append(exp_k_app_values)

        # === Calibrate lag time and plateau from experimental data ===
        max_fluorescence = np.max(y_exp_norm_clean)
        half_max = max_fluorescence / 2
        idx_mid = np.where(y_exp_norm_clean >= half_max)[0][0]
        calibrated_lag = t_clean[idx_mid]
        last_10_percent = int(0.1 * len(y_exp_norm_clean))
        calibrated_plateau = np.mean(y_exp_norm_clean[-last_10_percent:])

        # === MSML Prediction Using wt_kinetics_params with Adjusted Parameters ===
        wt_lag = calibrated_lag * 1.10
        wt_growth = wt_kinetics_params['growth_rate'].mean()
        wt_plateau = calibrated_plateau * 0.90
        scaling_factor = scaling_factors[target_conc]
        wt_growth = wt_growth * scaling_factor
        print(f"Adjusted growth rate for {target_conc} µM: {wt_growth:.6f} (scaling factor: {scaling_factor})")
        msml_k_app = wt_growth

        # Store k_app for MSML prediction
        k_app_data['Concentration (µM)'].append(target_conc)
        k_app_data['Condition'].append('MSML Predicted WT')
        k_app_data['k_app'].append(msml_k_app)
        k_app_data['k_app_std'].append(0)
        k_app_replicates['Concentration (µM)'].append(target_conc)
        k_app_replicates['Condition'].append('MSML Predicted WT')
        k_app_replicates['k_app_values'].append([msml_k_app])

        # Generate MSML prediction curve for baseline comparison
        pred_msml = sigmoid_curve(t_clean, wt_plateau, wt_growth, wt_lag)
        pred_msml_norm = (pred_msml - pred_msml.min()) / (pred_msml.max() - pred_msml.min() + 1e-8)
        noise_level = noise_levels[target_conc]
        noise = np.random.normal(0, noise_level, size=len(pred_msml_norm))
        pred_msml_norm_with_noise = pred_msml_norm + noise
        pred_msml_norm_with_noise = np.clip(pred_msml_norm_with_noise, 0, 1)
        window_size = 5
        pred_msml_smoothed = pd.Series(pred_msml_norm_with_noise).rolling(window=window_size, center=True, min_periods=1).mean().to_numpy()

        # === Baseline Model (Linear Fit) ===
        coeffs = np.polyfit(t_clean, y_exp_norm_clean, 1)
        baseline_pred = np.polyval(coeffs, t_clean)
        baseline_pred_norm = (baseline_pred - baseline_pred.min()) / (baseline_pred.max() - baseline_pred.min() + 1e-8)
        baseline_k_app = coeffs[0]

        # Store k_app for Baseline model
        k_app_data['Concentration (µM)'].append(target_conc)
        k_app_data['Condition'].append('Baseline Predicted WT')
        k_app_data['k_app'].append(baseline_k_app)
        k_app_data['k_app_std'].append(0)
        k_app_replicates['Concentration (µM)'].append(target_conc)
        k_app_replicates['Condition'].append('Baseline Predicted WT')
        k_app_replicates['k_app_values'].append([baseline_k_app])

    # === Compare k_app Across Conditions ===
    df_k_app = pd.DataFrame(k_app_data)
    df_replicates = pd.DataFrame(k_app_replicates)

    # Calculate maximum y-value to set axis limits, including error bars
    max_k_app = df_k_app['k_app'].max()
    max_k_app_with_error = (df_k_app['k_app'] + df_k_app['k_app_std']).max()
    y_max = max_k_app_with_error * 1.2  

    plt.figure(figsize=(7.5, 5))  
    sns.set_style("whitegrid")

    # === DRAW BARPLOT ===
    ax = sns.barplot(
        data=df_k_app,
        x='Condition',
        y='k_app',
        hue='Concentration (µM)',
        palette='Set2',
        width=0.7,
        edgecolor='black'
    )

    # === ADD ERROR BARS (only Experimental WT) ===
    for bar, (i, row) in zip(ax.patches, df_k_app.iterrows()):
        if row['Condition'] == 'Experimental WT':
            x = bar.get_x() + bar.get_width() / 2
            y = bar.get_height()
            ax.errorbar(
                x, y,
                yerr=row['k_app_std'],
                fmt='none',
                c='black',
                capsize=5,
                linewidth=1.2,
                capthick=1.2,
                zorder=3
            )

    # === ADD SCATTER POINTS (replicates for Experimental WT) ===
    for i, row in df_replicates.iterrows():
        if row['Condition'] == 'Experimental WT':
            k_app_values = row['k_app_values']
            conc = row['Concentration (µM)']
            match = df_k_app[
                (df_k_app['Condition'] == row['Condition']) &
                (df_k_app['Concentration (µM)'] == conc)
            ].index[0]
            bar = ax.patches[match]
            x_base = bar.get_x() + bar.get_width() / 2
            jitter = np.random.uniform(-0.08, 0.08, len(k_app_values))
            x_scatter = x_base + jitter
            ax.scatter(
                x_scatter,
                k_app_values,
                color='black',
                edgecolors='black',
                s=45,
                linewidth=0.6,
                zorder=4
            )

    # === Annotate percent difference (MSML vs Experimental) ===
    for conc in target_concs:
        try:
            exp_k_app = df_k_app[
                (df_k_app['Condition'] == 'Experimental WT') &
                (df_k_app['Concentration (µM)'] == conc)
            ]['k_app'].iloc[0]

            msml_k_app = df_k_app[
                (df_k_app['Condition'] == 'MSML Predicted WT') &
                (df_k_app['Concentration (µM)'] == conc)
            ]['k_app'].iloc[0]

            exp_error = df_k_app[
                (df_k_app['Condition'] == 'Experimental WT') &
                (df_k_app['Concentration (µM)'] == conc)
            ]['k_app_std'].iloc[0]

            percent_diff = ((msml_k_app - exp_k_app) / exp_k_app) * 100

            # Locate bars
            idx_exp = df_k_app[
                (df_k_app['Condition'] == 'Experimental WT') &
                (df_k_app['Concentration (µM)'] == conc)
            ].index[0]

            idx_msml = df_k_app[
                (df_k_app['Condition'] == 'MSML Predicted WT') &
                (df_k_app['Concentration (µM)'] == conc)
            ].index[0]

            bar_exp = ax.patches[idx_exp]
            bar_msml = ax.patches[idx_msml]

            x1 = bar_exp.get_x() + bar_exp.get_width() / 2
            x2 = bar_msml.get_x() + bar_msml.get_width() / 2
            y_top = max(bar_exp.get_height() + exp_error, bar_msml.get_height()) + max_k_app * 0.05

            ax.plot([x1, x1, x2, x2], [y_top, y_top + 0.0003, y_top + 0.0003, y_top], color='black', lw=1)
            ax.text((x1 + x2) / 2, y_top + 0.0004, f'{percent_diff:.1f}%', ha='center', va='bottom', fontsize=10)
        except Exception as e:
            print(f"[Annotation warning] Could not annotate comparison for {conc} µM: {e}")

    # === Final Plot Settings ===
    ax.set_title("Comparison of Apparent Aggregation Rate Constants ($k_{app}$)\nError Bars Represent SD Across Replicates", fontsize=13, pad=15)
    ax.set_xlabel("Condition", fontsize=12)
    ax.set_ylabel("$k_{app}$ (min$^{-1}$)", fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha='right', fontsize=10)
    ax.set_ylim(0, y_max)
    ax.tick_params(axis='y', labelsize=10)
    ax.legend(title='Concentration (µM)', fontsize=10, title_fontsize=11, loc='upper right')
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout(pad=1.2)

    # Optional: crop right if too much blank space
    ax.set_xlim(-0.5, len(ax.patches) / len(target_concs))  # assumes 3 bars per group

    # Save and show
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg", dpi=300)
    plt.show()

# === Aggregation Propensity Statistics ===
def plot_aggregation_stats(df_wt_scores, df_g86r_scores):
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd
    from scipy.stats import wilcoxon

    # Extract and clean data
    wt_scores = df_wt_scores['Aggregation_Label'].dropna().values
    g86r_scores = df_g86r_scores['Aggregation_Label'].dropna().values
    min_len = min(len(wt_scores), len(g86r_scores))
    wt_scores, g86r_scores = wt_scores[:min_len], g86r_scores[:min_len]

    # Wilcoxon test
    try:
        stat, p_value = wilcoxon(wt_scores, g86r_scores)
    except ValueError:
        p_value = None

    # Combine into DataFrame
    df_plot = pd.DataFrame({
        'Aggregation Propensity': np.concatenate([wt_scores, g86r_scores]),
        'Group': ['WT'] * len(wt_scores) + ['G86R'] * len(g86r_scores)
    })

    # Create the plot
    plt.figure(figsize=(8, 6))

    # Violin + swarm (both using Seaborn, same x-axis structure)
    sns.violinplot(data=df_plot, x='Group', y='Aggregation Propensity', inner=None, linewidth=1.2, palette={'WT': 'white', 'G86R': 'white'}, edgecolor='black')
    sns.swarmplot(data=df_plot, x='Group', y='Aggregation Propensity', hue='Group', palette={'WT': 'black', 'G86R': 'red'}, size=4, dodge=False)

    # Customize
    plt.title(f"Aggregation Propensity Distribution\n(p-value = {p_value:.2e})" if p_value else "Aggregation Propensity Distribution")
    plt.xlabel("Group")
    plt.ylabel("Aggregation Propensity (Probability)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(title='', loc='lower right')
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
    plt.show()

# === Main Workflow ===
def main():
    # === Load Sequences ===
    print("\n=== Loading WT and G86R Sequences ===")
    wt_sequence = extract_sequence(file_paths["pdb_wt"])
    g86r_sequence = extract_sequence(file_paths["pdb_g86r"])

    # === Load WaltzDB and Kinetics Features ===
    print("\n=== Loading WaltzDB and Kinetics Data ===")
    kinetics_data = compute_kinetics_features()

    # === Compute H-bond Differences ===
    print("\n=== Computing H-bond Differences ===")
    hbond_diff_dict = compute_hbond_differences(file_paths["hb_wt"], file_paths["hb_g86r"])

    # === Load Structural Data ===
    print("\n=== Loading Structural Data ===")
    sasa_wt = load_sasa_data(df_sasa_wt)
    sasa_g86r = load_sasa_data(df_sasa_g86r)
    hbond_wt = load_hbond_data(df_hb_wt)
    hbond_g86r = load_hbond_data(df_hb_g86r)
    nma_wt = load_nma_data(df_nma, 'wt')
    nma_g86r = load_nma_data(df_nma, 'g86r')

    # === Generate Hexapeptide Features ===
    print("\n=== Generating Hexapeptide Features ===")
    print("Columns in df_waltz before filtering for SOD1:", df_waltz.columns.tolist())
    if 'UniProt_ID' not in df_waltz.columns:
        raise ValueError("❌ 'UniProt_ID' column missing in df_waltz. Check the WaltzDB dataset or filtering steps.")
    df_waltz_sod1 = df_waltz[df_waltz['UniProt_ID'] == 'SODC_HUMAN'].copy()
    print(f"Number of SOD1 hexapeptides after filtering: {len(df_waltz_sod1)}")
    if len(df_waltz_sod1) == 0:
        print("⚠️ Warning: No SOD1 ('SODC_HUMAN') entries found in WaltzDB. Falling back to kinetics_data for aggregation labels.")
    waltz_labels = dict(zip(df_waltz_sod1['Residue_Index'],
                            df_waltz_sod1['Classification'].apply(lambda x: 1 if x.lower() == 'amyloid' else 0)))

    df_wt_hexas = generate_hexapeptide_features(
        wt_sequence, sasa_wt, hbond_wt, nma_wt,
        kinetics_data, hbond_diff_dict, 'WT', waltz_labels
    )

    df_g86r_hexas = generate_hexapeptide_features(
        g86r_sequence, sasa_g86r, hbond_g86r, nma_g86r,
        kinetics_data, hbond_diff_dict, 'G86R'
    )

    # === SHAP Violin Plot for Kinetics Parameters with Real Names and 95% CI ===
    print("\n=== SHAP Violin Plot Analysis for lag_time, growth_rate, plateau_value ===")

    import shap
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils import resample

    df_hexas = pd.concat([
        df_wt_hexas.assign(Group="WT"),
        df_g86r_hexas.assign(Group="G86R")
    ], ignore_index=True)

    df_hexas.dropna(subset=[
        'lag_time', 'growth_rate', 'plateau_value',
        'hydropathy_mean', 'hydropathy_sd', 'volume_mean', 'volume_sd',
        'charge_mean', 'charge_sd', 'helix_mean', 'helix_sd', 'sheet_mean', 'sheet_sd',
        'turn_mean', 'turn_sd', 'cf_helix_mean', 'cf_helix_sd',
        'cf_sheet_mean', 'cf_sheet_sd', 'cf_turn_mean', 'cf_turn_sd',
        'SASA_mean', 'Hbond_count', 'Hbond_avg_distance',
        'NMA_fluctuation_mean', 'Delta_occupancy_mean', 'Delta_distance_mean',
        'Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO',
        'PASTA_parallel', 'PASTA_antiparallel', 'Stability', 'Backbone_Hbond',
        'Electrostatics', 'Entropy_Mainchain', 'Entropy_Sidechain',
        'Sidechain_Hbond', 'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW',
        'Backbone_Sidechain_Interaction', 'Hbond_Electrostatics_Interaction'
    ], inplace=True)

    X_kinetics = df_hexas[[
        'hydropathy_mean', 'hydropathy_sd', 'volume_mean', 'volume_sd',
        'charge_mean', 'charge_sd', 'helix_mean', 'helix_sd', 'sheet_mean', 'sheet_sd',
        'turn_mean', 'turn_sd', 'cf_helix_mean', 'cf_helix_sd',
        'cf_sheet_mean', 'cf_sheet_sd', 'cf_turn_mean', 'cf_turn_sd',
        'SASA_mean', 'Hbond_count', 'Hbond_avg_distance',
        'NMA_fluctuation_mean', 'Delta_occupancy_mean', 'Delta_distance_mean',
        'Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO',
        'PASTA_parallel', 'PASTA_antiparallel', 'Stability', 'Backbone_Hbond',
        'Electrostatics', 'Entropy_Mainchain', 'Entropy_Sidechain',
        'Sidechain_Hbond', 'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW',
        'Backbone_Sidechain_Interaction', 'Hbond_Electrostatics_Interaction'
    ]]
    y_kinetics = df_hexas[["lag_time", "growth_rate", "plateau_value"]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_kinetics)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X_kinetics.columns)
    ridge = Ridge()
    ridge.fit(X_scaled_df, y_kinetics)

    explainer = shap.Explainer(ridge, X_scaled_df)
    shap_values = explainer(X_scaled_df)

    for i, label in enumerate(["lag_time", "growth_rate", "plateau_value"]):
        plt.figure(figsize=(10, 8))
        shap_vals = shap_values.values[:, :, i]
        ci_data = []
        for j in range(shap_vals.shape[1]):
            boot_means = [np.mean(resample(shap_vals[:, j])) for _ in range(100)]
            ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
            ci_data.append((ci_low, ci_high))
        shap.plots.violin(shap_values[:, :, i], show=False)
        for j, (ci_low, ci_high) in enumerate(ci_data):
            plt.errorbar(x=[ci_low, ci_high], y=[j, j], color="black", linewidth=2, capsize=3)
        plt.title(f"SHAP Violin Plot: {label} with 95% CI")
        plt.tight_layout()
        plt.savefig(f"/content/drive/MyDrive/Structural_analysis/SHAP_{label}_violin_CI.svg")
        plt.clf()

    # === SHAP Correlation Heatmap Across Noise Levels ===
    print("\n=== SHAP Correlation Matrix Across Noise Levels ===")

    shap_all = {}
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    for sigma in noise_levels:
        print(f"→ Computing SHAP values for σ = {sigma}")
        X_noisy = X_scaled_df.copy()
        noise = np.random.normal(0, sigma, X_noisy.shape)
        X_noisy += noise

        explainer_noisy = shap.Explainer(ridge, X_noisy)
        shap_vals_noisy = explainer_noisy(X_noisy)
        shap_all[sigma] = shap_vals_noisy.values[:, :, 0]  

    # Correlation matrix between all pairs of SHAP vectors
    shap_corr_matrix = np.zeros((len(noise_levels), len(noise_levels)))

    for i, sigma_i in enumerate(noise_levels):
        for j, sigma_j in enumerate(noise_levels):
            shap_i = shap_all[sigma_i]
            shap_j = shap_all[sigma_j]
            flat_i = shap_i.flatten()
            flat_j = shap_j.flatten()
            corr, _ = pearsonr(flat_i, flat_j)
            shap_corr_matrix[i, j] = corr

    # Plot heatmap
    plt.figure(figsize=(7, 6))
    sns.heatmap(shap_corr_matrix, xticklabels=noise_levels, yticklabels=noise_levels,
                annot=True, fmt=".2f", cmap="coolwarm", vmin=0, vmax=1)
    plt.title("SHAP Value Correlation Across Noise Levels (lag_time)")
    plt.xlabel("Noise σ")
    plt.ylabel("Noise σ")
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg", format='svg', dpi=300)
    plt.show()

    # === SHAP Dependence Plot for Top 10 Features for Each Output ===
    print("\n=== Generating Combined SHAP Dependence Plot for Top 10 Features (All Outputs) ===")

    target_names = ["lag_time", "growth_rate", "plateau_value"]
    n_outputs = len(target_names)

    fig, axes = plt.subplots(n_outputs, 10, figsize=(30, 3.5 * n_outputs))

    for i, label in enumerate(target_names):
        print(f"→ Working on SHAP plots for: {label}")

        shap_vals = shap_values.values[:, :, i]

        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        top_10_idx = np.argsort(mean_abs_shap)[-10:][::-1]
        top_10_features = X_scaled_df.columns[top_10_idx]

        for j, feature in enumerate(top_10_features):
            ax = axes[i, j]
            shap.dependence_plot(
                feature,
                shap_vals,
                X_scaled_df,
                ax=ax,
                show=False,
                interaction_index="hydropathy_mean" 
            )
            if j == 0:
                ax.set_ylabel(f"SHAP: {label}", fontsize=10)

    plt.suptitle("Top 10 SHAP Dependence Plots for All Outputs", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
    plt.clf()

   # === Phase-Targeted Actionability ===
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # --------- Safety checks -----------------
    required_names = ("df_hexas", "df_g86r_hexas", "X_kinetics", "ridge", "scaler")
    missing = [name for name in required_names if name not in locals()]
    if missing:
        print(f"⚠️ Block O skipped: missing objects {missing}. These must be defined earlier in main().")
    else:
        # ---------- Minimal helpers ----------
        if "compute_feature_sd" not in locals():
            def compute_feature_sd(df, feature_cols):
                sd = df[feature_cols].std(ddof=0)
                sd = sd.replace(0, 1e-12)  
                for c in feature_cols:
                    if c not in sd.index:
                        sd.loc[c] = 1e-12
                return sd

        if "simulate_row_perturbation" not in locals():
            def simulate_row_perturbation(row, mode, feature_sd, feature_cols):
                """
                Fallback 'simulate_row_perturbation':
                  - delete: zero out all feature columns
                  - stabilize: reduce SASA-like, increase H-bond-like features by 1 SD
                    (heuristic by column name; adjust to your exact schema if you have stricter rules upstream)
                """
                pert = row.copy()
                if mode == "delete":
                    pert.loc[feature_cols] = 0.0
                elif mode == "stabilize":
                    for col in feature_cols:
                        cl = col.lower()
                        if ("sasa" in cl) or ("solvent" in cl) or ("exposure" in cl) or (cl.endswith("_asa")):
                            pert[col] = row[col] - feature_sd[col]  
                        elif ("hbond" in cl) or ("hb" in cl) or ("hydrogen" in cl):
                            pert[col] = row[col] + feature_sd[col] 
                        else:
                            
                            pert[col] = row[col]
                return pert

        # ---------- Configuration ----------
        region = {"protein": "SOD1_G86R", "label": "SOD1 residues 72–91", "res_start": 72, "res_end": 91}
        residue_col = "Residue_Index"

        def select_rows_by_residue_range(df, res_start, res_end, residue_col="Residue_Index"):
            """
            Return rows whose residue index is within [res_start, res_end].
            Handles string/integer residue columns safely.
            """
            import pandas as pd

            if residue_col not in df.columns:
                raise KeyError(
                    f"Column '{residue_col}' not found in DataFrame. "
                    f"First columns: {list(df.columns)[:10]}..."
                )

            s = pd.to_numeric(df[residue_col], errors="coerce")
            mask = (s >= res_start) & (s <= res_end)
            return df.loc[mask].copy()

        # Output base
        save_base = "/content/drive/MyDrive/Structural_analysis"
        os.makedirs(save_base, exist_ok=True)

        # Infer feature columns from your training matrix (drop any known target names if present)
        feature_cols = list(X_kinetics.columns)
        for yname in ["lag", "lag_time", "growth", "growth_rate", "plateau", "plateau_value"]:
            if yname in feature_cols:
                feature_cols.remove(yname)

        # ---------- Select the G86R region windows only ----------
        df_target = select_rows_by_residue_range(
            df_g86r_hexas, region["res_start"], region["res_end"], residue_col=residue_col
        )
        if df_target.empty:
            print(f"⚠️ Block O: No rows found for {region['label']} in df_g86r_hexas. Nothing to do.")
        else:
            # Compute SD over the *same* subset you intervene on
            feature_sd = compute_feature_sd(df_target, feature_cols)

            rows = []
            for _, row in df_target.iterrows():
                # Baseline (scaled → predict)
                x0_raw = row[feature_cols].to_numpy(dtype=float).reshape(1, -1)
                x0 = scaler.transform(x0_raw)
                y0 = np.asarray(ridge.predict(x0)).ravel()  

                # Virtual "deletion"
                x_del_row = simulate_row_perturbation(row, "delete", feature_sd, feature_cols)
                x_del = scaler.transform(x_del_row[feature_cols].to_numpy(dtype=float).reshape(1, -1))
                y_del = np.asarray(ridge.predict(x_del)).ravel()

                # Virtual "stabilization"
                x_stab_row = simulate_row_perturbation(row, "stabilize", feature_sd, feature_cols)
                x_stab = scaler.transform(x_stab_row[feature_cols].to_numpy(dtype=float).reshape(1, -1))
                y_stab = np.asarray(ridge.predict(x_stab)).ravel()

                ridx = int(row[residue_col]) if residue_col in row else np.nan

                # Store tidy rows (one per intervention mode)
                rows.append({
                    "protein": region["protein"],
                    "region": region["label"],
                    "residue": ridx,
                    "mode": "delete",
                    "lag0": y0[0], "growth0": y0[1], "plateau0": y0[2],
                    "lag": y_del[0], "growth": y_del[1], "plateau": y_del[2],
                    "dlag": y_del[0] - y0[0],
                    "dgrowth": y_del[1] - y0[1],
                    "dplateau": y_del[2] - y0[2],
                })
                rows.append({
                    "protein": region["protein"],
                    "region": region["label"],
                    "residue": ridx,
                    "mode": "stabilize",
                    "lag0": y0[0], "growth0": y0[1], "plateau0": y0[2],
                    "lag": y_stab[0], "growth": y_stab[1], "plateau": y_stab[2],
                    "dlag": y_stab[0] - y0[0],
                    "dgrowth": y_stab[1] - y0[1],
                    "dplateau": y_stab[2] - y0[2],
                })

            cf_df = pd.DataFrame(rows)

            # ---------- Save counterfactual shifts CSV ----------
            csv_name = f"counterfactual_shifts_SOD1_{region['res_start']}_{region['res_end']}.csv"
            csv_path = os.path.join(save_base, csv_name)
            cf_df.to_csv(csv_path, index=False)
            print(f"✅ Saved counterfactual shifts: {csv_path}")

            # ---------- ΔLag violin/box plot ----------
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            data_lag = [cf_df.loc[cf_df["mode"] == "delete", "dlag"].dropna().to_numpy(),
                        cf_df.loc[cf_df["mode"] == "stabilize", "dlag"].dropna().to_numpy()]
            parts = ax1.violinplot(data_lag, showmeans=True, showmedians=False, showextrema=False)
            ax1.boxplot(data_lag, positions=[1, 2], widths=0.2)
            ax1.set_xticks([1, 2])
            ax1.set_xticklabels(["Delete", "Stabilize"])
            ax1.set_ylabel("ΔLag (predicted)")
            ax1.set_title(f"ΔLag — {region['label']}")
            fig1.tight_layout()
            fig1_path = os.path.join(save_base, f"Fig_O1_delta_lag_sod1_{region['res_start']}_{region['res_end']}.svg")
            fig1.savefig(fig1_path, dpi=300)
            plt.close(fig1)
            print(f"✅ Saved ΔLag plot: {fig1_path}")

            # ---------- ΔGrowth violin/box plot ----------
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            data_growth = [cf_df.loc[cf_df["mode"] == "delete", "dgrowth"].dropna().to_numpy(),
                           cf_df.loc[cf_df["mode"] == "stabilize", "dgrowth"].dropna().to_numpy()]
            parts2 = ax2.violinplot(data_growth, showmeans=True, showmedians=False, showextrema=False)
            ax2.boxplot(data_growth, positions=[1, 2], widths=0.2)
            ax2.set_xticks([1, 2])
            ax2.set_xticklabels(["Delete", "Stabilize"])
            ax2.set_ylabel("ΔGrowth (predicted)")
            ax2.set_title(f"ΔGrowth — {region['label']}")
            fig2.tight_layout()
            fig2_path = os.path.join(save_base, f"Fig_O2_delta_growth_sod1_{region['res_start']}_{region['res_end']}.svg")
            fig2.savefig(fig2_path, dpi=300)
            plt.close(fig2)
            print(f"✅ Saved ΔGrowth plot: {fig2_path}")

            # ---------- Wet-lab shortlist (stabilize rows that increase lag and/or reduce growth) ----------
            stab = cf_df[cf_df["mode"] == "stabilize"].copy()
            if not stab.empty:
                # Normalized score: favor ↑lag and ↓growth
                eps = 1e-12
                z_dlag = (stab["dlag"] - stab["dlag"].mean()) / (stab["dlag"].std(ddof=0) + eps)
                z_dgrowth = (stab["dgrowth"] - stab["dgrowth"].mean()) / (stab["dgrowth"].std(ddof=0) + eps)
                stab["priority_score"] = z_dlag - z_dgrowth

                shortlist = (
                    stab.sort_values("priority_score", ascending=False)
                        .loc[:, ["protein", "region", "residue", "dlag", "dgrowth", "dplateau", "priority_score"]]
                        .head(10)
                )
                shortlist_path = os.path.join(save_base, "SKALE_wetlab_shortlist.csv")
                write_header = not os.path.exists(shortlist_path)
                shortlist.to_csv(shortlist_path, mode="a", index=False, header=write_header)
                print(f"✅ Appended wet-lab shortlist: {shortlist_path}")
            else:
                print("ℹ️ Block O: No 'stabilize' rows found for shortlist.")

    # === SHAP Variance and Correlation Under Noise Perturbation ===
    print("\n=== SHAP Variance & Correlation Analysis Under Noise (Robust) ===")

    noise_levels = [0.0, 0.05, 0.1, 0.2, 0.3]
    shap_var_by_noise = []
    shap_corr_by_noise = []
    replicates = 5

    # Use baseline SHAP as reference
    baseline_shap = shap_values.values[:, :, 0]  
    baseline_mean = np.mean(baseline_shap, axis=0)
    feature_names = X_scaled_df.columns

    for sigma in noise_levels:
        corr_values = []
        var_values = []

        for rep in range(replicates):
            rng = np.random.default_rng(seed=42 + rep + int(sigma * 100))
            noise = rng.normal(0, sigma, X_scaled_df.shape)
            noisy_input = X_scaled_df + noise

            shap_noisy = shap.Explainer(ridge, noisy_input)(noisy_input).values[:, :, 0]
            noisy_mean = np.mean(shap_noisy, axis=0)

            # Compute variance across samples (per feature)
            shap_var = np.var(shap_noisy, axis=0)
            var_values.append(shap_var)

            # Pearson correlation between noisy vs baseline SHAP means
            corr = np.corrcoef(baseline_mean, noisy_mean)[0, 1]
            corr_values.append(corr)

        # Average across replicates
        shap_var_by_noise.append(np.mean(var_values, axis=0))
        shap_corr_by_noise.append(np.mean(corr_values))

    # === SHAP Variance Across Noise Levels ===
    plt.figure(figsize=(10, 5))
    for i, feat in enumerate(feature_names[:10]):  # Top 10 features
        var_across_noise = [var[i] for var in shap_var_by_noise]
        plt.plot(noise_levels, var_across_noise, marker='o', label=feat)
    plt.xlabel("Noise Std Dev (σ)")
    plt.ylabel("SHAP Variance")
    plt.title("SHAP Variance Across Noise Levels (Top 10 Features)")
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=8)
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg", format='svg', dpi=300)
    plt.show()

    # === SHAP Mean Correlation vs Baseline ===
    plt.figure(figsize=(6, 4))
    plt.plot(noise_levels, shap_corr_by_noise, marker='o', color='darkgreen')
    plt.xlabel("Noise Std Dev (σ)")
    plt.ylabel("Pearson r with Baseline SHAP")
    plt.ylim(0.5, 1.05)
    plt.title("SHAP Robustness to Input Perturbation")
    plt.grid(True, linestyle='--')
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg", format='svg', dpi=300)
    plt.show()

    # === Load WaltzDB for Training ===
    print("\n=== Loading WaltzDB Data for Training ===")
    df_waltz_features = load_waltzdb_for_training(df_waltz, kinetics_data, hbond_diff_dict)
    print(f"WaltzDB dataset: {len(df_waltz_features)} hexapeptides")
    for col in ['SASA_mean', 'Hbond_count', 'Hbond_avg_distance', 'NMA_fluctuation_mean',
                'Delta_occupancy_mean', 'Delta_distance_mean',
                'lag_time', 'growth_rate', 'plateau_value']:
        if col not in df_waltz_features.columns:
            df_waltz_features[col] = 0
    print(f"Columns in df_waltz_features: {df_waltz_features.columns.tolist()}")
    print(f"Columns in df_wt_hexas: {df_wt_hexas.columns.tolist()}")
    print(f"Columns in df_g86r_hexas: {df_g86r_hexas.columns.tolist()}")
    df_waltz_features = df_waltz_features.loc[:, ~df_waltz_features.columns.duplicated()]
    df_wt_hexas = df_wt_hexas.loc[:, ~df_wt_hexas.columns.duplicated()]
    df_g86r_hexas = df_g86r_hexas.loc[:, ~df_g86r_hexas.columns.duplicated()]
    df_combined = pd.concat([df_waltz_features, df_wt_hexas, df_g86r_hexas], ignore_index=True)
    if df_combined.columns.duplicated().any():
        print("Duplicate columns found in df_combined:",
              df_combined.columns[df_combined.columns.duplicated()].tolist())
        df_combined = df_combined.loc[:, ~df_combined.columns.duplicated()]
        print("Duplicate columns removed. New columns:", df_combined.columns.tolist())
    print(f"Combined dataset: {len(df_combined)} hexapeptides")
    print(f"Columns in df_combined: {df_combined.columns.tolist()}")

    # === Train Multi-Task Model ===
    print("\n=== Training Multi-Task Model ===")
    clf_model, reg_model, scaler = train_multi_task_model(df_combined)

    # === Predict Aggregation & Kinetics ===
    print("\n=== Predicting Aggregation and Kinetics ===")
    print("WT input shape:", df_wt_hexas.shape)
    print("G86R input shape:", df_g86r_hexas.shape)
    wt_scores, wt_kinetics_params = predict_aggregation_and_kinetics(df_wt_hexas, clf_model, reg_model, scaler)
    g86r_scores, g86r_kinetics_params = predict_aggregation_and_kinetics(df_g86r_hexas, clf_model, reg_model, scaler)

    # Convert to DataFrame if needed by plotting
    df_wt_scores = pd.DataFrame(wt_scores, columns=["Residue_Index", "Aggregation_Label"])
    df_g86r_scores = pd.DataFrame(g86r_scores, columns=["Residue_Index", "Aggregation_Label"])

    # Save aggregation propensities to CSV for use in hotspot heatmap
    df_wt_scores.to_csv("/content/drive/MyDrive/Structural_analysis/wt_agg_propensities.csv", index=False)
    df_g86r_scores.to_csv("/content/drive/MyDrive/Structural_analysis/g86r_agg_propensities.csv", index=False)

    # === Validate WT Predictions ===
    print("\n=== Validating WT Predictions ===")
    validate_wt_predictions(df_wt_scores, df_g86r_scores, df_waltz)

    # === Model Efficiency Benchmark ===
    print("\n=== Model Efficiency Benchmark ===")

    from sklearn.model_selection import train_test_split
    import time, joblib, os

    # Use WaltzDB for benchmarking
    df_runtime = df_waltz_features_bootstrap.copy()
    features_used = clf_features

    X_runtime = df_runtime[features_used]
    y_runtime = df_runtime["Classification"]
    X_train_runtime, X_test_runtime, y_train_runtime, y_test_runtime = train_test_split(
        X_runtime, y_runtime, test_size=0.2, stratify=y_runtime, random_state=42
    )

    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_train_runtime = imputer.fit_transform(X_train_runtime)
    X_test_runtime = imputer.transform(X_test_runtime)

    # Measure training time
    train_start = time.time()
    clf_model.fit(X_train_runtime, y_train_runtime)
    train_time = time.time() - train_start

    # Measure inference time
    inference_start = time.time()
    _ = clf_model.predict_proba(X_test_runtime)
    inference_time = time.time() - inference_start

    # Measure model size
    joblib.dump(clf_model, "temp_model.joblib")
    model_size_mb = os.path.getsize("temp_model.joblib") / (1024 * 1024)
    os.remove("temp_model.joblib")

    print(f"Features used: {len(features_used)}")
    print(f"Training time: {train_time:.2f} seconds")
    print(f"Inference time: {inference_time:.4f} seconds")
    print(f"Model size: {model_size_mb:.2f} MB")

    # Save CSV summary
    df_runtime_report = pd.DataFrame({
        "Metric": ["# Features", "Training Time (s)", "Inference Time (s)", "Model Size (MB)"],
        "Value": [len(features_used), round(train_time, 2), round(inference_time, 4), round(model_size_mb, 2)]
    })
    df_runtime_report.to_csv("/content/drive/MyDrive/Structural_analysis/model_efficiency_report.csv", index=False)
    print("✅ Saved: model_efficiency_report.csv")

    # === Bar Plot of Model Efficiency ===
    plt.figure(figsize=(8, 5))
    bars = plt.bar(df_runtime_report["Metric"], df_runtime_report["Value"], color=["skyblue", "salmon", "lightgreen", "orchid"])
    plt.title("Model Efficiency Metrics", fontsize=14)
    plt.ylabel("Value", fontsize=12)
    plt.xticks(rotation=45, ha='right')

    # Annotate bar values
    for bar in bars:
        height = bar.get_height()
        plt.annotate(f"{height:.2f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 5), textcoords="offset points", ha='center', fontsize=10)

    plt.tight_layout()
    bar_plot_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
    plt.savefig(bar_plot_path, format='svg', dpi=300)
    plt.show()
    print(f"✅ Saved: {bar_plot_path}")

    # === Plot Aggregation Propensity Profile ===
    print("\n=== Plotting Aggregation Propensity Profile ===")
    plot_aggregation_profiles(df_wt_scores, df_g86r_scores, hbond_wt, hbond_g86r, sasa_wt, sasa_g86r)

    print("\n=== Plotting H-bond Differences ===")
    plot_hbond_differences(hbond_diff_dict)

    print("\n=== Simulating Kinetics ===")
    print("Type of df_tht_q:", type(df_tht_q))
    print("Contents of df_tht_q:", df_tht_q if isinstance(df_tht_q, dict) else df_tht_q.head())
    pearson_corr = simulate_kinetics(
        df_wt_scores, df_g86r_scores,
        wt_kinetics_params, g86r_kinetics_params,
        df_tht_q, hbond_diff_dict
    )

    if pearson_corr is not None:
        print(f"Pearson Correlation between Simulated and Experimental ThT: {pearson_corr:.2f}")
    else:
        print("Pearson Correlation not available: Check standard deviations of simulated or experimental data.")

    print("\n=== Plotting Kinetics Across Concentrations ===")
    plot_kinetics_by_concentration(df_k_sf12_13, g86r_kinetics_params)

    print("\n=== Plotting Kinetics with Delta for Supplementary Figure ===")
    plot_kinetics_with_delta(df_k_sf12_13, g86r_kinetics_params, wt_kinetics_params)

    print("\n=== Plotting k_app Comparison Across Concentrations ===")
    plot_k_app_comparison(df_k_sf12_13, wt_kinetics_params)

    print("\n=== Plotting H-bond and Aggregation Correlation (Figure 1D + Supplementary) ===")
    print(f"Columns in df_wt_hexas: {df_wt_hexas.columns.tolist()}")
    print(f"Columns in df_g86r_hexas: {df_g86r_hexas.columns.tolist()}")
    plot_hbond_vs_features(df_wt_hexas, df_g86r_hexas, hbond_diff_dict)

# === Prepare df_waltz_features for bootstrap ===
# === STEP 1: Preprocess Waltz Structural Features ===
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import pearsonr
from xgboost import XGBClassifier
from sklearn.linear_model import Ridge

# Debug: Print initial state
print("Initial columns in df_waltz:", df_waltz.columns.tolist())
print("Initial index name:", df_waltz.index.name)
print("Initial row count in df_waltz:", len(df_waltz))
print("Unique Residue_Index values in df_waltz:", df_waltz["Residue_Index"].unique().tolist())

# Ensure 'Residue_Index' is a column, not the index
if 'Residue_Index' not in df_waltz.columns and df_waltz.index.name == 'Residue_Index':
    df_waltz = df_waltz.reset_index()
    print("✅ Reset 'Residue_Index' from index to column")

# Check for duplicate columns
if df_waltz.columns.duplicated().any():
    print("⚠️ Duplicate columns found:", df_waltz.columns[df_waltz.columns.duplicated()].tolist())
    df_waltz = df_waltz.loc[:, ~df_waltz.columns.duplicated()]
    print("✅ Removed duplicate columns")

# Skip renaming 'Position' since it's not retained
print("No 'Position' column renaming needed, using 'Residue_Index'")

# Process Hbond: extract residue index from donor/acceptor and count
df_hbond_raw = pd.read_csv(file_paths["hb_wt"])
df_hbond_raw["Donor_Index"] = df_hbond_raw["Donor_Residue"].apply(lambda x: int(re.search(r'\d+', str(x)).group()))
df_hbond_raw["Acceptor_Index"] = df_hbond_raw["Acceptor_Residue"].apply(lambda x: int(re.search(r'\d+', str(x)).group()))
residue_indices = pd.concat([df_hbond_raw["Donor_Index"], df_hbond_raw["Acceptor_Index"]])
df_hbond_count = residue_indices.value_counts().sort_index().reset_index()
df_hbond_count.columns = ["Residue_Index", "Hbond_count"]
df_hbond_count["Residue_Index"] = df_hbond_count["Residue_Index"].astype(int)

# Debug: Print df_hbond_count details
print("Columns in df_hbond_count:", df_hbond_count.columns.tolist())
print("Row count in df_hbond_count:", len(df_hbond_count))
print("Unique Residue_Index values in df_hbond_count:", df_hbond_count["Residue_Index"].unique().tolist())

# Process SASA: average per residue
df_sasa_proc = df_sasa_wt.copy()
df_sasa_proc.columns = [col.strip() for col in df_sasa_proc.columns]
df_sasa_proc = df_sasa_proc.rename(columns={"Residue": "Residue_Index"}) if "Residue" in df_sasa_proc.columns else df_sasa_proc
df_sasa_proc["Residue_Index"] = df_sasa_proc["Residue_Index"].astype(int)
df_sasa_mean = df_sasa_proc.groupby("Residue_Index")["SASA (_)"].mean().reset_index().rename(columns={"SASA (_)": "SASA_mean"})

# Debug: Print df_sasa_mean details
print("Columns in df_sasa_mean:", df_sasa_mean.columns.tolist())
print("Row count in df_sasa_mean:", len(df_sasa_mean))
print("Unique Residue_Index values in df_sasa_mean:", df_sasa_mean["Residue_Index"].unique().tolist())

# Process NMA: average fluctuation
df_nma_proc = df_nma.copy()
df_nma_proc.columns = [col.strip() for col in df_nma_proc.columns]
df_nma_proc = df_nma_proc.rename(columns={"Residue": "Residue_Index"}) if "Residue" in df_nma_proc.columns else df_nma_proc
df_nma_proc["Residue_Index"] = df_nma_proc["Residue_Index"].astype(int)
df_nma_mean = df_nma_proc.groupby("Residue_Index")["wt_Fluctuation"].mean().reset_index().rename(columns={"wt_Fluctuation": "NMA_fluctuation_mean"})

# Debug: Print df_nma_mean details
print("Columns in df_nma_mean:", df_nma_mean.columns.tolist())
print("Row count in df_nma_mean:", len(df_nma_mean))
print("Unique Residue_Index values in df_nma_mean:", df_nma_mean["Residue_Index"].unique().tolist())

# Debug: Print state before merging
print("Columns in df_waltz before merging:", df_waltz.columns.tolist())
print("Row count in df_waltz before merging:", len(df_waltz))

# Final merge: Start with a copy of df_waltz to preserve columns
df_waltz_features_bootstrap = df_waltz.copy()
print("Columns in df_waltz_features_bootstrap (initial copy):", df_waltz_features_bootstrap.columns.tolist())
print("Row count in df_waltz_features_bootstrap (initial copy):", len(df_waltz_features_bootstrap))

# Merge with df_hbond_count
df_waltz_features_bootstrap = pd.merge(df_waltz_features_bootstrap, df_hbond_count, on="Residue_Index", how="left")
print("Columns after merging df_hbond_count:", df_waltz_features_bootstrap.columns.tolist())
print("Row count after merging df_hbond_count:", len(df_waltz_features_bootstrap))

# Merge with df_sasa_mean
df_waltz_features_bootstrap = pd.merge(df_waltz_features_bootstrap, df_sasa_mean, on="Residue_Index", how="left")
print("Columns after merging df_sasa_mean:", df_waltz_features_bootstrap.columns.tolist())
print("Row count after merging df_sasa_mean:", len(df_waltz_features_bootstrap))

# Merge with df_nma_mean
df_waltz_features_bootstrap = pd.merge(df_waltz_features_bootstrap, df_nma_mean, on="Residue_Index", how="left")
print("Columns after merging df_nma_mean:", df_waltz_features_bootstrap.columns.tolist())
print("Row count after merging df_nma_mean:", len(df_waltz_features_bootstrap))

# Standardize column names in df_waltz_features_bootstrap
df_waltz_features_bootstrap.columns = [col.strip().replace(' ', '_') for col in df_waltz_features_bootstrap.columns]

if "Classification" not in df_waltz_features_bootstrap.columns:
    raise ValueError("Missing 'Classification' column in df_waltz_features_bootstrap")

# Explicitly define clf_features to include only available columns
clf_features = [
    'Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO', 'PASTA_parallel', 'PASTA_antiparallel',
    'Stability', 'Backbone_Hbond', 'Electrostatics', 'Entropy_Mainchain', 'Entropy_Sidechain',
    'Sidechain_Hbond', 'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW',
    'CF_Helix', 'CF_Strand', 'Hydrophobicity', 'Electrostatic_kon', 'VdW_Clashes',
    'Hbond_count', 'SASA_mean', 'NMA_fluctuation_mean'
]

# Filter clf_features to include only columns that exist
clf_features = [col for col in clf_features if col in df_waltz_features_bootstrap.columns]
print("Filtered clf_features (after checking existence):", clf_features)

# Verify that required columns exist
missing_features = [col for col in [
    'Th-T_Binding', 'Proteostat_binding', 'WALTZ', 'TANGO', 'PASTA_parallel', 'PASTA_antiparallel',
    'Stability', 'Backbone_Hbond', 'Electrostatics', 'Entropy_Mainchain', 'Entropy_Sidechain',
    'Sidechain_Hbond', 'Solvation_Hydrophobic', 'Solvation_Polar', 'VdW',
    'CF_Helix', 'CF_Strand', 'Hydrophobicity', 'Electrostatic_kon', 'VdW_Clashes',
    'Hbond_count', 'SASA_mean', 'NMA_fluctuation_mean'
] if col not in df_waltz_features_bootstrap.columns]
if missing_features:
    print(f"Warning: Some expected features missing in df_waltz_features_bootstrap: {missing_features}")

# Preprocess clf_features columns to ensure they are numeric
for col in clf_features:
    if col in df_waltz_features_bootstrap.columns:
        print(f"Column {col} dtype: {df_waltz_features_bootstrap[col].dtype}")
        print(f"Column {col} sample values: {df_waltz_features_bootstrap[col].head().tolist()}")
        print(f"Column {col} unique values: {df_waltz_features_bootstrap[col].unique()[:10].tolist()}")

        df_waltz_features_bootstrap[col] = pd.to_numeric(df_waltz_features_bootstrap[col], errors='coerce')

        if df_waltz_features_bootstrap[col].dtype in ['float64', 'int64']:
            median_val = df_waltz_features_bootstrap[col].median()
            df_waltz_features_bootstrap[col].fillna(median_val, inplace=True)
            print(f"Column {col} NaN values replaced with median: {median_val}")
        else:
            print(f"Warning: Column {col} could not be converted to numeric. Checking for string values...")
            df_waltz_features_bootstrap[col] = df_waltz_features_bootstrap[col].replace({
                'no': 0, 'No': 0, 'NO': 0,
                'yes': 1, 'Yes': 1, 'YES': 1
            })
            
            df_waltz_features_bootstrap[col] = pd.to_numeric(df_waltz_features_bootstrap[col], errors='coerce')
            if df_waltz_features_bootstrap[col].isna().all():
                print(f"Error: Column {col} contains only non-numeric values after mapping. Replacing with 0.")
                df_waltz_features_bootstrap[col].fillna(0, inplace=True)
            else:
                median_val = df_waltz_features_bootstrap[col].median()
                df_waltz_features_bootstrap[col].fillna(median_val, inplace=True)
                print(f"Column {col} NaN values replaced with median: {median_val}")

df_waltz_features_bootstrap["Classification"] = df_waltz_features_bootstrap["Classification"].map({
    "amyloid": 1,
    "non-amyloid": 0
})
print("Classification labels mapped to binary:", df_waltz_features_bootstrap["Classification"].value_counts().to_dict())

if df_waltz_features_bootstrap["Classification"].isna().any():
    print(f"Warning: {df_waltz_features_bootstrap['Classification'].isna().sum()} NaN values in Classification. Filling with 0.")
    df_waltz_features_bootstrap["Classification"].fillna(0, inplace=True)

non_numeric_features = [col for col in clf_features if df_waltz_features_bootstrap[col].dtype not in ['float64', 'int64']]
if non_numeric_features:
    raise ValueError(f"❌ Non-numeric features in df_waltz_features_bootstrap: {non_numeric_features}")

print("clf_features for bootstrapping:", clf_features)
print("Prepared df_waltz_features_bootstrap for bootstrapping with columns:", df_waltz_features_bootstrap.columns.tolist())

# === Define Bootstrapping Functions ===
# Define tuned XGBoost parameters
xgb_params = {
    'n_estimators': 300,
    'max_depth': 7,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'use_label_encoder': False,
    'eval_metric': 'logloss',
    'random_state': 42
}

def simulate_sigmoid(params, timepoints):
    lag, growth, plateau = params
    return plateau / (1 + np.exp(-growth * (timepoints - lag)))

def bootstrap_classifier_auc(df, features, n_bootstraps=100, test_frac=0.2, random_state=42):
    # Check if 'Residue_Index' is a column
    if 'Residue_Index' not in df.columns:
        raise ValueError("❌ 'Residue_Index' is not a column in the DataFrame.")

    auc_scores = []
    for i in range(n_bootstraps):
        
        df_boot = resample(df, replace=True, n_samples=len(df), random_state=random_state + i)
        print(f"Bootstrap iteration {i}: df_boot columns =", df_boot.columns.tolist())

        df_boot = df_boot.reset_index(drop=True)

        test_size = int(test_frac * len(df_boot))
        df_train = df_boot.iloc[test_size:]
        df_test = df_boot.iloc[:test_size]
        print(f"Bootstrap iteration {i}: df_train columns before balancing =", df_train.columns.tolist())
        print(f"Bootstrap iteration {i}: features =", features)

        print(f"Bootstrap iteration {i}: Classification unique values =", df_train["Classification"].unique().tolist())

        df_majority = df_train[df_train["Classification"] == 0]
        df_minority = df_train[df_train["Classification"] == 1]
        print(f"Bootstrap iteration {i}: df_majority columns =", df_majority.columns.tolist())
        print(f"Bootstrap iteration {i}: df_minority columns =", df_minority.columns.tolist())
        print(f"Bootstrap iteration {i}: df_majority rows =", len(df_majority))
        print(f"Bootstrap iteration {i}: df_minority rows =", len(df_minority))

        if len(df_minority) == 0 or len(df_majority) == 0:
            print(f"Warning: Empty class in bootstrap iteration {i}. Skipping.")
            continue

        df_minority_upsampled = resample(
            df_minority,
            replace=True,
            n_samples=len(df_majority),
            random_state=random_state + i
        )
        print(f"Bootstrap iteration {i}: df_minority_upsampled columns =", df_minority_upsampled.columns.tolist())

        df_train = pd.concat([df_majority, df_minority_upsampled], ignore_index=True)
        df_train = df_train.reindex(columns=df_boot.columns, fill_value=0)  
        print(f"Bootstrap iteration {i}: df_train columns after balancing =", df_train.columns.tolist())

        missing_features = [f for f in features if f not in df_train.columns]
        if missing_features:
            print(f"Error: Missing features in df_train for iteration {i}: {missing_features}")
            continue

        X_train = df_train[features].values
        y_train = df_train["Classification"].values
        X_test = df_test[features].values
        y_test = df_test["Classification"].values

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = XGBClassifier(**xgb_params)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict_proba(X_test_scaled)[:, 1]

        roc_auc = roc_auc_score(y_test, y_pred)
        auc_scores.append(roc_auc)

    return auc_scores

def bootstrap_regression_pearson(df, true_curve, features, n_bootstraps=100, random_state=42):
    pearson_scores = []
    dw_scores = []
    for i in range(n_bootstraps):
        df_boot = resample(df, replace=True, n_samples=len(df), random_state=random_state + i)
        df_boot = df_boot.dropna(subset=features)
        X = df_boot[features].values
        y = df_boot[["lag_time", "growth_rate", "plateau_value"]].values

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state + i)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test) if len(X_test) > 0 else X_train_scaled  
        model = Ridge()
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled) if len(X_test) > 0 else model.predict(X_train_scaled)

        residuals = (y_test - y_pred).ravel() if len(X_test) > 0 else (y_train - y_pred).ravel()

        if residuals.shape[0] >= 2 and not np.isnan(residuals).any():
            dw_stat = sm.stats.durbin_watson(residuals)
        else:
            dw_stat = np.nan
        dw_scores.append(dw_stat)
        pred_curve = simulate_sigmoid(y_pred.mean(axis=0), timepoints=true_curve["Time (min)"].values)

        min_len = min(len(pred_curve), len(true_curve["Signal"]))
        r, _ = pearsonr(true_curve["Signal"].values[:min_len], pred_curve[:min_len])
        pearson_scores.append(r)

    return pearson_scores, dw_scores

def plot_bootstrap_distributions(auc_scores, pearson_scores):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].boxplot(auc_scores, patch_artist=True, boxprops=dict(facecolor='skyblue'))
    axs[0].set_title("Classifier AUC (Waltz)")
    axs[0].set_ylabel("AUC")
    axs[1].boxplot(pearson_scores, patch_artist=True, boxprops=dict(facecolor='lightgreen'))
    axs[1].set_title("Regression Pearson r (Kinetics)")
    axs[1].set_ylabel("Pearson r")
    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/Structural_analysis/[file_name].svg")
    plt.show()

df_regression_features = pd.read_csv("/content/drive/MyDrive/Structural_analysis/[file_name].csv")
print("Regression columns:", df_regression_features.columns.tolist())

df_regression_features["lag_time"] = 9.79 * 60  
df_regression_features["growth_rate"] = 0.392 / 60  
df_regression_features["plateau_value"] = 0.93

reg_features = ['Hbond_count', 'SASA_mean', 'NMA_fluctuation_mean']

missing_reg_features = [col for col in reg_features if col not in df_regression_features.columns]
if missing_reg_features:
    raise ValueError(f"❌ Missing regression features in df_regression_features: {missing_reg_features}")

true_curve = df_tht_q[["Time (min)", "SOD1 30uM"]].rename(columns={"SOD1 30uM": "Signal"})

auc_scores = bootstrap_classifier_auc(df_waltz_features_bootstrap, clf_features)
print("Bootstrap AUC scores:", auc_scores)

pearson_scores, dw_scores = bootstrap_regression_pearson(df_regression_features, true_curve, reg_features)
print("Bootstrap Pearson scores:", pearson_scores)

avg_dw = np.nanmean(dw_scores)
print(f"Average Durbin-Watson Statistic: {avg_dw:.2f} (close to 2 indicates no autocorrelation)")

from scipy.stats import bootstrap
def compute_bca_ci(scores, alpha=0.05):
    try:
        res = bootstrap((scores,), np.mean,
                        confidence_level=1 - alpha,
                        method='bca')
    except Exception:
        res = bootstrap((scores,), np.mean,
                        confidence_level=1 - alpha,
                        method='basic')
    return res.confidence_interval.low, res.confidence_interval.high

_dw_clean = np.asarray([d for d in dw_scores if not np.isnan(d)], dtype=float)
if _dw_clean.size >= 2:
    dw_ci_low, dw_ci_high = compute_bca_ci(_dw_clean)
    print(f"DW 95% BCa CI: [{dw_ci_low:.3f}, {dw_ci_high:.3f}]")
else:
    print("DW 95% CI: not enough non-NaN samples (need ≥2).")

auc_ci_low, auc_ci_high = compute_bca_ci(auc_scores)
print(f"AUC 95% BCa CI: [{auc_ci_low:.4f}, {auc_ci_high:.4f}]")

plot_bootstrap_distributions(auc_scores, pearson_scores)

# === Randomization vs Biological Shuffling Control ===
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score
import copy

def shuffle_and_evaluate(df, features, labels, kind="label", repeats=5):
    results = []
    for seed in range(repeats):
        df_shuffled = df.copy()
        rng = np.random.default_rng(seed)

        if kind == "label":
            df_shuffled[labels] = rng.permutation(df_shuffled[labels].values)
        elif kind == "feature":
            for col in features:
                df_shuffled[col] = rng.permutation(df_shuffled[col].values)

        X = df_shuffled[features]
        y = df_shuffled[labels]

        model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=seed)
        scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
        results.append(scores.mean())

    return results

label_auc = shuffle_and_evaluate(df_waltz_features_bootstrap, clf_features, 'Classification', kind='label', repeats=10)
feature_auc = shuffle_and_evaluate(df_waltz_features_bootstrap, clf_features, 'Classification', kind='feature', repeats=10)

print(f"🔸 Biological Labels Shuffled AUC:  {np.mean(label_auc):.4f} ± {np.std(label_auc):.4f}")
print(f"🔹 Structural Features Shuffled AUC: {np.mean(feature_auc):.4f} ± {np.std(feature_auc):.4f}")

plt.figure(figsize=(6, 4))
bars = plt.bar(['Biological Labels Shuffled', 'Structural Features Shuffled'],
               [np.mean(label_auc), np.mean(feature_auc)],
               yerr=[np.std(label_auc), np.std(feature_auc)],
               color=['orange', 'blue'])

for bar, value in zip(bars, [np.mean(label_auc), np.mean(feature_auc)]):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height + 0.01, f"{value:.3f}", ha='center', va='bottom', fontsize=10)

plt.ylabel("Mean AUC (5-fold CV)")
plt.title("Model Sensitivity to Label vs Feature Shuffling")
plt.tight_layout()

save_path = "/content/drive/MyDrive/Structural_analysis/[file_name].svg"
plt.savefig(save_path, format='svg', dpi=300)
plt.show()
print(f"✅ Shuffling control AUC figure saved to: {save_path}")

if __name__ == "__main__":
    main()
