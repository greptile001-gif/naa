# #!/usr/bin/env python3
# """
# Collect min/max statistics for all observation features in DeepRMSAEnv.
# This script does NOT modify the environment - it only analyzes and reports statistics.

# Usage:
#     python analyze_observation_ranges.py --topology nsfnet --samples 2000
# """

# import numpy as np
# import json
# import pickle
# import argparse
# from pathlib import Path
# from collections import defaultdict
# from typing import Dict, List
# import sys

# # Add your project path if needed
# # sys.path.append(str(Path(__file__).parent.parent))

# from optical_rl_gym.envs import DeepRMSAEnv


# class ObservationStatisticsCollector:
#     """
#     Collect statistics for observation space features without modifying the environment.
#     """
    
#     def __init__(self, env: DeepRMSAEnv):
#         """
#         Initialize statistics collector.
        
#         Args:
#             env: DeepRMSAEnv instance
#         """
#         self.env = env



#         # Detect environment type inline
#         class_name = self.env.__class__.__name__
#         if 'DeepRMSA' in class_name:
#             self.env_type = 'DeepRMSAEnv'
#         else:
#             self.env_type = 'RMSAEnv'
        
#         print(f"Detected environment type: {self.env_type}")
        
#         # Storage for feature values
#         self.feature_samples = {
#             # Path-level features
#             'slots_per_path': [],
            
#             # Spectrum features (per band, per path)
#             'spectrum': {
#                 band: {
#                     'N_FS': [],           # Total available frequency slots
#                     'N_FSB': [],          # Number of free spectrum blocks
#                     'N_FSB_prime': [],    # Number of blocks that fit the service
#                     'I_start': [],        # Starting index of first fit block
#                     'S_first': [],        # Size of first fit block
#                     'S_FSB': [],          # Average block size
#                 } for band in range(env.num_bands)
#             },
            
#             # Link features (per band)
#             'link': {
#                 band: {
#                     'utilization': [],
#                     'fragmentation': [],
#                     'connections_score': [],
#                     'active_connections': [],
#                     'osnr_margin': [],
#                     'available_slots_ratio': [],
#                     'available_blocks': [],
#                     'avg_block_size_ratio': [],
#                     'largest_block_ratio': [],
#                 } for band in range(env.num_bands)
#             },
            
#             # General link features (not band-specific)
#             'spans_score': [],
#         }
        
#         self.stats = None
    
#     def collect(self, num_samples: int = 2000, policy: str = 'heuristic', verbose: bool = True):
#         """
#         Collect feature statistics by running the environment.
        
#         Args:
#             num_samples: Number of service requests to sample
#             policy: 'random' or 'heuristic'
#             verbose: Print progress
            
#         Returns:
#             Dictionary of computed statistics
#         """
#         if verbose:
#             print("\n" + "="*80)
#             print(f"COLLECTING OBSERVATION STATISTICS ({num_samples} samples)")
#             print("="*80)
#             print(f"Topology: {self.env.topology.number_of_nodes()} nodes, "
#                   f"{self.env.topology.number_of_edges()} edges")
#             print(f"Number of bands: {self.env.num_bands}")
#             print(f"K-paths: {self.env.k_paths}")
#             print(f"Policy: {policy}")
#             print("="*80 + "\n")
        
#         # Reset environment
#         self.env.reset(only_episode_counters=False)
        
#         samples_collected = 0
#         services_accepted = 0
#         services_rejected = 0
        
#         while samples_collected < num_samples:
#             # Collect features from current observation
#             self._collect_features()
            
#             # Get action
#             if policy == 'random':
#                 action = self._get_random_action()
#             elif policy == 'heuristic':
#                 action = self._get_heuristic_action()
#             else:
#                 raise ValueError(f"Unknown policy: {policy}")
            
#             # Step environment
#             _, _, done, _ = self.env.step(action)
            
#             # Track statistics
#             if self.env.current_service.accepted:
#                 services_accepted += 1
#             else:
#                 services_rejected += 1
            
#             samples_collected += 1
            
#             # Progress update
#             if verbose and samples_collected % 200 == 0:
#                 acceptance_rate = services_accepted / samples_collected * 100
#                 print(f"Progress: {samples_collected:4d}/{num_samples} | "
#                       f"Accepted: {services_accepted:4d} ({acceptance_rate:5.1f}%) | "
#                       f"Rejected: {services_rejected:4d}")
            
#             if done:
#                 self.env.reset(only_episode_counters=False)
        
#         # Compute statistics
#         self.stats = self._compute_statistics()
        
#         if verbose:
#             print("\n" + "="*80)
#             print("COLLECTION COMPLETE")
#             print("="*80)
#             print(f"Total samples collected: {samples_collected}")
#             print(f"Services accepted: {services_accepted} ({services_accepted/samples_collected*100:.1f}%)")
#             print(f"Services rejected: {services_rejected} ({services_rejected/samples_collected*100:.1f}%)")
#             print("="*80 + "\n")
        
#         return self.stats
    
#     def _collect_features(self):
#         """Collect all feature values from current observation state"""
#         src = self.env.current_service.source
#         dst = self.env.current_service.destination
#         paths = self.env.k_shortest_paths[(src, dst)]
        
#         # 1. Slots per path
#         for path in paths:
#             slots = self.env.get_number_slots(path, self.env.num_bands, 0, self.env.modulations)
#             if slots > 0:
#                 self.feature_samples['slots_per_path'].append(slots)
        
#         # 2. Spectrum distribution features (per path, per band)
#         for path_idx, path in enumerate(paths):
#             for band in range(self.env.num_bands):
#                 available_slots = self.env.get_available_slots(path, band)
#                 num_slots = self.env.get_number_slots(path, self.env.num_bands, band, self.env.modulations)
#                 initial_indices, lengths = self.env.get_available_blocks(
#                     path_idx, self.env.num_bands, band, self.env.modulations
#                 )
                
#                 # Calculate spectrum features
#                 N_FS = np.sum(available_slots)
#                 N_FSB = len(lengths)
#                 N_FSB_prime = len([l for l in lengths if l >= num_slots]) if num_slots > 0 else 0
#                 I_start = initial_indices[0] if len(initial_indices) > 0 else -1
#                 S_first = lengths[0] if len(lengths) > 0 else -1
#                 S_FSB = np.mean(lengths) if len(lengths) > 0 else 0
                
#                 # Store samples
#                 self.feature_samples['spectrum'][band]['N_FS'].append(N_FS)
#                 self.feature_samples['spectrum'][band]['N_FSB'].append(N_FSB)
#                 self.feature_samples['spectrum'][band]['N_FSB_prime'].append(N_FSB_prime)
                
#                 if I_start >= 0:
#                     self.feature_samples['spectrum'][band]['I_start'].append(I_start)
#                 if S_first >= 0:
#                     self.feature_samples['spectrum'][band]['S_first'].append(S_first)
#                 if S_FSB > 0:
#                     self.feature_samples['spectrum'][band]['S_FSB'].append(S_FSB)
        
#         # 3. Link features (per link, per band)
#         for node1, node2 in self.env.topology.edges():
#             link_idx = self.env.topology[node1][node2]["index"]
            
#             # General link feature: spans score
#             num_spans = self.env.topology.graph['link_spans'][link_idx]
#             max_spans = self.env.max_spans
#             spans_score = 1 - (num_spans / max_spans) if max_spans > 0 else 1
#             self.feature_samples['spans_score'].append(spans_score)
            
#             # Band-specific link features
#             for band in range(self.env.num_bands):
#                 link_spectrum = self.env.get_link_available_slots(link_idx, band)
#                 band_size = self.env.band_sizes[band]
                
#                 # Get blocks
#                 blocks = self._get_blocks(link_spectrum)
                
#                 # Calculate features
#                 N_FS = np.sum(link_spectrum)
#                 N_FSB = len(blocks)
                
#                 active_connections, avg_osnr_margin = self.env.count_active_connections_osnr_margin(
#                     link_idx, band
#                 )
                
#                 utilization = 1 - (N_FS / band_size)
#                 fragmentation = self.env.calculate_entropy_fragmentation(link_spectrum)
#                 max_connections_band = self.env.max_connections[band]
#                 connections_score = 1 - (active_connections / max_connections_band) if max_connections_band > 0 else 1
#                 available_slots_ratio = N_FS / band_size
#                 avg_block_size_ratio = (np.mean(blocks) / band_size) if blocks else 0
#                 largest_block_ratio = (max(blocks) / band_size) if blocks else 0
                
#                 # Store samples
#                 self.feature_samples['link'][band]['utilization'].append(utilization)
#                 self.feature_samples['link'][band]['fragmentation'].append(fragmentation)
#                 self.feature_samples['link'][band]['connections_score'].append(connections_score)
#                 self.feature_samples['link'][band]['active_connections'].append(active_connections)
                
#                 if avg_osnr_margin != 0:
#                     self.feature_samples['link'][band]['osnr_margin'].append(avg_osnr_margin)
                
#                 self.feature_samples['link'][band]['available_slots_ratio'].append(available_slots_ratio)
#                 self.feature_samples['link'][band]['available_blocks'].append(N_FSB)
#                 self.feature_samples['link'][band]['avg_block_size_ratio'].append(avg_block_size_ratio)
#                 self.feature_samples['link'][band]['largest_block_ratio'].append(largest_block_ratio)
    
#     def _get_blocks(self, spectrum):
#         """Extract contiguous blocks from spectrum"""
#         blocks = []
#         current_block = 0
#         for slot in spectrum:
#             if slot == 1:
#                 current_block += 1
#             elif current_block > 0:
#                 blocks.append(current_block)
#                 current_block = 0
#         if current_block > 0:
#             blocks.append(current_block)
#         return blocks
    
#     def _get_random_action(self):
#         """Get random action"""
#         return self.env.action_space.sample()
    



#     def _get_heuristic_action(self):
#         """Get heuristic action in RMSAEnv format [path, band, slot]"""
#         from optical_rl_gym.envs.rmsa_env import shortest_available_path_first_fit_debug
        
#         path, band, initial_slot = shortest_available_path_first_fit_debug(self.env)
        
#         # Return as list (RMSAEnv format)
#         return [path, band, initial_slot]

#     def _compute_statistics(self) -> Dict:
#         """
#         Compute min/max and percentile statistics from collected samples.
        
#         Returns:
#             Dictionary with statistics for each feature
#         """
#         stats = {
#             'metadata': {
#                 'num_bands': self.env.num_bands,
#                 'k_paths': self.env.k_paths,
#                 'num_nodes': self.env.topology.number_of_nodes(),
#                 'num_edges': self.env.topology.number_of_edges(),
#                 'band_sizes': self.env.band_sizes,
#             }
#         }
        
#         # 1. Slots per path
#         if self.feature_samples['slots_per_path']:
#             stats['slots_per_path'] = self._compute_feature_stats(
#                 self.feature_samples['slots_per_path']
#             )
        
#         # 2. Spectrum features (per band)
#         stats['spectrum'] = {}
#         for band in range(self.env.num_bands):
#             band_name = self.env.BAND_CONFIG[band]['name']
#             stats['spectrum'][f'band_{band}'] = {'name': band_name}
            
#             for feature_name, samples in self.feature_samples['spectrum'][band].items():
#                 if samples:
#                     stats['spectrum'][f'band_{band}'][feature_name] = self._compute_feature_stats(samples)
        
#         # 3. Link features (per band)
#         stats['link'] = {}
#         for band in range(self.env.num_bands):
#             band_name = self.env.BAND_CONFIG[band]['name']
#             stats['link'][f'band_{band}'] = {'name': band_name}
            
#             for feature_name, samples in self.feature_samples['link'][band].items():
#                 if samples:
#                     stats['link'][f'band_{band}'][feature_name] = self._compute_feature_stats(samples)
        
#         # 4. General link features
#         if self.feature_samples['spans_score']:
#             stats['spans_score'] = self._compute_feature_stats(
#                 self.feature_samples['spans_score']
#             )
        
#         return stats
    
#     def _compute_feature_stats(self, samples: List[float]) -> Dict:
#         """
#         Compute comprehensive statistics for a feature.
        
#         Args:
#             samples: List of feature values
            
#         Returns:
#             Dictionary with min, max, mean, std, percentiles
#         """
#         samples = np.array(samples)
#         samples = samples[np.isfinite(samples)]  # Remove NaN/Inf
        
#         if len(samples) == 0:
#             return {
#                 'count': 0,
#                 'min': 0.0, 'max': 0.0,
#                 'mean': 0.0, 'std': 0.0, 'median': 0.0,
#                 'p01': 0.0, 'p05': 0.0, 'p10': 0.0, 'p25': 0.0,
#                 'p75': 0.0, 'p90': 0.0, 'p95': 0.0, 'p99': 0.0
#             }
        
#         return {
#             'count': int(len(samples)),
#             'min': float(np.min(samples)),
#             'max': float(np.max(samples)),
#             'mean': float(np.mean(samples)),
#             'std': float(np.std(samples)),
#             'median': float(np.median(samples)),
#             'p01': float(np.percentile(samples, 1)),
#             'p05': float(np.percentile(samples, 5)),
#             'p10': float(np.percentile(samples, 10)),
#             'p25': float(np.percentile(samples, 25)),
#             'p75': float(np.percentile(samples, 75)),
#             'p90': float(np.percentile(samples, 90)),
#             'p95': float(np.percentile(samples, 95)),
#             'p99': float(np.percentile(samples, 99))
#         }
    
#     def print_statistics(self):
#         """Print statistics in a readable format"""
#         if self.stats is None:
#             print("No statistics collected yet. Run collect() first.")
#             return
        
#         print("\n" + "="*80)
#         print("OBSERVATION FEATURE STATISTICS")
#         print("="*80)
        
#         # Metadata
#         meta = self.stats['metadata']
#         print("\nNetwork Configuration:")
#         print(f"  Nodes: {meta['num_nodes']}")
#         print(f"  Edges: {meta['num_edges']}")
#         print(f"  Bands: {meta['num_bands']}")
#         print(f"  K-paths: {meta['k_paths']}")
#         print(f"  Band sizes: {meta['band_sizes']}")
        
#         # Slots per path
#         if 'slots_per_path' in self.stats:
#             print("\n" + "-"*80)
#             print("SLOTS PER PATH")
#             print("-"*80)
#             self._print_feature_stats(self.stats['slots_per_path'])
        
#         # Spectrum features (per band)
#         if 'spectrum' in self.stats:
#             for band_key in sorted(self.stats['spectrum'].keys()):
#                 band_stats = self.stats['spectrum'][band_key]
#                 band_name = band_stats.get('name', band_key)
                
#                 print("\n" + "="*80)
#                 print(f"SPECTRUM FEATURES - {band_name.upper()}")
#                 print("="*80)
                
#                 for feature_name in ['N_FS', 'N_FSB', 'N_FSB_prime', 'I_start', 'S_first', 'S_FSB']:
#                     if feature_name in band_stats:
#                         print(f"\n{feature_name}:")
#                         self._print_feature_stats(band_stats[feature_name], indent=2)
        
#         # Link features (per band)
#         if 'link' in self.stats:
#             for band_key in sorted(self.stats['link'].keys()):
#                 band_stats = self.stats['link'][band_key]
#                 band_name = band_stats.get('name', band_key)
                
#                 print("\n" + "="*80)
#                 print(f"LINK FEATURES - {band_name.upper()}")
#                 print("="*80)
                
#                 feature_names = [
#                     'utilization', 'fragmentation', 'connections_score',
#                     'active_connections', 'osnr_margin', 'available_slots_ratio',
#                     'available_blocks', 'avg_block_size_ratio', 'largest_block_ratio'
#                 ]
                
#                 for feature_name in feature_names:
#                     if feature_name in band_stats:
#                         print(f"\n{feature_name}:")
#                         self._print_feature_stats(band_stats[feature_name], indent=2)
        
#         # General link features
#         if 'spans_score' in self.stats:
#             print("\n" + "="*80)
#             print("GENERAL LINK FEATURES")
#             print("="*80)
#             print("\nspans_score:")
#             self._print_feature_stats(self.stats['spans_score'], indent=2)
        
#         print("\n" + "="*80 + "\n")
    
#     def _print_feature_stats(self, stats: Dict, indent: int = 0):
#         """Print statistics for a single feature"""
#         ind = "  " * indent
#         print(f"{ind}Count:       {stats['count']}")
#         print(f"{ind}Min:         {stats['min']:.6f}")
#         print(f"{ind}Max:         {stats['max']:.6f}")
#         print(f"{ind}Mean:        {stats['mean']:.6f}")
#         print(f"{ind}Std:         {stats['std']:.6f}")
#         print(f"{ind}Median:      {stats['median']:.6f}")
#         print(f"{ind}Percentiles:")
#         print(f"{ind}  P01:       {stats['p01']:.6f}")
#         print(f"{ind}  P05:       {stats['p05']:.6f}")
#         print(f"{ind}  P25 (Q1):  {stats['p25']:.6f}")
#         print(f"{ind}  P75 (Q3):  {stats['p75']:.6f}")
#         print(f"{ind}  P95:       {stats['p95']:.6f}")
#         print(f"{ind}  P99:       {stats['p99']:.6f}")
    
#     def save_statistics(self, filepath: str, format: str = 'json'):
#         """
#         Save statistics to file.
        
#         Args:
#             filepath: Output file path
#             format: 'json' or 'pickle'
#         """
#         if self.stats is None:
#             raise ValueError("No statistics to save. Run collect() first.")
        
#         filepath = Path(filepath)
#         filepath.parent.mkdir(parents=True, exist_ok=True)
        
#         if format == 'json':
#             with open(filepath, 'w') as f:
#                 json.dump(self.stats, f, indent=2)
#             print(f"✓ Statistics saved to {filepath} (JSON format)")
        
#         elif format == 'pickle':
#             with open(filepath, 'wb') as f:
#                 pickle.dump(self.stats, f)
#             print(f"✓ Statistics saved to {filepath} (Pickle format)")
        
#         else:
#             raise ValueError(f"Unknown format: {format}. Use 'json' or 'pickle'.")
    
#     def generate_normalization_code(self, output_file: str = None):
#         """
#         Generate Python code for normalization based on collected statistics.
        
#         Args:
#             output_file: Optional file to save the code
#         """
#         if self.stats is None:
#             raise ValueError("No statistics available. Run collect() first.")
        
#         code = self._generate_code()
        
#         if output_file:
#             with open(output_file, 'w') as f:
#                 f.write(code)
#             print(f"✓ Normalization code saved to {output_file}")
#         else:
#             print("\n" + "="*80)
#             print("GENERATED NORMALIZATION CODE")
#             print("="*80)
#             print(code)
#             print("="*80 + "\n")
        
#         return code
    
#     def _generate_code(self) -> str:
#         """Generate normalization code based on statistics"""
#         code_lines = [
#             "# Auto-generated normalization constants",
#             "# Generated from observation statistics",
#             "",
#             "import numpy as np",
#             "",
#             "class NormalizationConstants:",
#             "    \"\"\"Normalization constants for DeepRMSAEnv observation space\"\"\"",
#             "    ",
#             "    def __init__(self):",
#         ]
        
#         # Slots per path
#         if 'slots_per_path' in self.stats:
#             s = self.stats['slots_per_path']
#             code_lines.extend([
#                 "        # Slots per path",
#                 f"        self.slots_per_path_min = {s['min']:.6f}",
#                 f"        self.slots_per_path_max = {s['max']:.6f}",
#                 f"        self.slots_per_path_p01 = {s['p01']:.6f}",
#                 f"        self.slots_per_path_p99 = {s['p99']:.6f}",
#                 "",
#             ])
        
#         # Spectrum features
#         code_lines.append("        # Spectrum features per band")
#         code_lines.append("        self.spectrum = {}")
        
#         for band in range(self.env.num_bands):
#             band_key = f'band_{band}'
#             if band_key in self.stats.get('spectrum', {}):
#                 band_stats = self.stats['spectrum'][band_key]
#                 code_lines.append(f"        self.spectrum[{band}] = {{}}")
                
#                 for feature_name in ['N_FS', 'N_FSB', 'N_FSB_prime', 'I_start', 'S_first', 'S_FSB']:
#                     if feature_name in band_stats:
#                         s = band_stats[feature_name]
#                         code_lines.extend([
#                             f"        self.spectrum[{band}]['{feature_name}'] = {{",
#                             f"            'min': {s['min']:.6f}, 'max': {s['max']:.6f},",
#                             f"            'p01': {s['p01']:.6f}, 'p99': {s['p99']:.6f}",
#                             f"        }}"
#                         ])
        
#         code_lines.append("")
        
#         # Link features
#         code_lines.append("        # Link features per band")
#         code_lines.append("        self.link = {}")
        
#         for band in range(self.env.num_bands):
#             band_key = f'band_{band}'
#             if band_key in self.stats.get('link', {}):
#                 band_stats = self.stats['link'][band_key]
#                 code_lines.append(f"        self.link[{band}] = {{}}")
                
#                 feature_names = [
#                     'utilization', 'fragmentation', 'connections_score',
#                     'active_connections', 'osnr_margin', 'available_slots_ratio',
#                     'available_blocks', 'avg_block_size_ratio', 'largest_block_ratio'
#                 ]
                
#                 for feature_name in feature_names:
#                     if feature_name in band_stats:
#                         s = band_stats[feature_name]
#                         code_lines.extend([
#                             f"        self.link[{band}]['{feature_name}'] = {{",
#                             f"            'min': {s['min']:.6f}, 'max': {s['max']:.6f},",
#                             f"            'p01': {s['p01']:.6f}, 'p99': {s['p99']:.6f}",
#                             f"        }}"
#                         ])
        
#         code_lines.append("")
        
#         # General features
#         if 'spans_score' in self.stats:
#             s = self.stats['spans_score']
#             code_lines.extend([
#                 "        # General link features",
#                 f"        self.spans_score_min = {s['min']:.6f}",
#                 f"        self.spans_score_max = {s['max']:.6f}",
#                 f"        self.spans_score_p01 = {s['p01']:.6f}",
#                 f"        self.spans_score_p99 = {s['p99']:.6f}",
#                 "",
#             ])
        
#         # Add normalization methods
#         code_lines.extend([
#             "    def normalize_minmax(self, value, feature_min, feature_max):",
#             "        \"\"\"Min-max normalization to [0, 1]\"\"\"",
#             "        if feature_max == feature_min:",
#             "            return 0.0",
#             "        normalized = (value - feature_min) / (feature_max - feature_min)",
#             "        return np.clip(normalized, 0, 1)",
#             "",
#             "    def normalize_percentile(self, value, p01, p99):",
#             "        \"\"\"Percentile-based normalization (robust to outliers)\"\"\"",
#             "        if p99 == p01:",
#             "            return 0.0",
#             "        normalized = (value - p01) / (p99 - p01)",
#             "        return np.clip(normalized, 0, 1)",
#         ])
        
#         return "\n".join(code_lines)


# def main():
#     """Main function for command-line usage"""
#     parser = argparse.ArgumentParser(
#         description='Analyze observation feature ranges for RMSAEnv'
#     )
#     parser.add_argument(
#         '--topology',
#         type=str,
#         default='nsfnet',
#         help='Topology name (e.g., nsfnet, cost239, usnet)'
#     )
#     parser.add_argument(
#         '--samples',
#         type=int,
#         default=2000,
#         help='Number of samples to collect'
#     )
#     parser.add_argument(
#         '--policy',
#         type=str,
#         default='heuristic',
#         choices=['random', 'heuristic'],
#         help='Policy for action selection'
#     )
#     parser.add_argument(
#         '--num-bands',
#         type=int,
#         default=2,
#         help='Number of bands (1 or 2)'
#     )
#     parser.add_argument(
#         '--k-paths',
#         type=int,
#         default=5,
#         help='Number of k-shortest paths'
#     )
#     parser.add_argument(
#         '--output',
#         type=str,
#         default='observation_stats.json',
#         help='Output JSON file for statistics'
#     )
#     parser.add_argument(
#         '--generate-code',
#         action='store_true',
#         help='Generate normalization code'
#     )
#     parser.add_argument(
#         '--code-output',
#         type=str,
#         default='normalization_constants.py',
#         help='Output file for generated normalization code'
#     )
    
#     args = parser.parse_args()
    
#     print("="*80)
#     print("OBSERVATION STATISTICS ANALYSIS")
#     print("="*80)
#     print(f"Topology:     {args.topology}")
#     print(f"Samples:      {args.samples}")
#     print(f"Policy:       {args.policy}")
#     print(f"Bands:        {args.num_bands}")
#     print(f"K-paths:      {args.k_paths}")
#     print(f"Output:       {args.output}")
#     print("="*80)

#     # Load topology
#     topology_name = 'nsfnet_chen'
#     k_paths = 5
#     with open(f'topologies/{topology_name}_{k_paths}-paths_new.h5', 'rb') as f:
#         topology = pickle.load(f)
    
#     # Create environment - USE RMSAEnv, NOT DeepRMSAEnv
#     print("\nCreating environment...")
#     from optical_rl_gym.envs import RMSAEnv  # ← Import RMSAEnv
    
#     env = RMSAEnv(  # ← Use RMSAEnv directly
#         num_bands=args.num_bands,
#         topology=topology,
#         episode_length=500,
#         k_paths=args.k_paths,
#         allow_rejection=False,
#     )
#     print("✓ Environment created (RMSAEnv)")
    
#     # Collect statistics
#     print("\nCollecting statistics...")
#     collector = ObservationStatisticsCollector(env)
#     stats = collector.collect(
#         num_samples=args.samples,
#         policy=args.policy,
#         verbose=True
#     )
    
#     # Print statistics
#     collector.print_statistics()
    
#     # Save statistics
#     print(f"\nSaving statistics to {args.output}...")
#     collector.save_statistics(args.output, format='json')
    
#     # Also save as pickle
#     pickle_path = Path(args.output).with_suffix('.pkl')
#     collector.save_statistics(str(pickle_path), format='pickle')
    
#     # Generate normalization code
#     if args.generate_code:
#         print(f"\nGenerating normalization code...")
#         collector.generate_normalization_code(args.code_output)
    
#     print("\n" + "="*80)
#     print("ANALYSIS COMPLETE")
#     print("="*80)
#     print(f"\nStatistics saved to:")
#     print(f"  - JSON:   {args.output}")
#     print(f"  - Pickle: {pickle_path}")
#     if args.generate_code:
#         print(f"  - Code:   {args.code_output}")
#     print("\n" + "="*80 + "\n")


# if __name__ == '__main__':
#     main()

# if __name__ == '__main__':
#     main()


#!/usr/bin/env python3
"""
Collect min/max statistics for all observation features in DeepRMSAEnv.
"""

import numpy as np
import json
import pickle
import argparse
from pathlib import Path
from typing import Dict, List

from optical_rl_gym.envs import DeepRMSAEnv


class ObservationStatisticsCollector:
    """
    Collect statistics for observation space features.
    """
    
    def __init__(self, env):
        self.env = env
        
        print(f"Statistics collector initialized for: {self.env.__class__.__name__}")
        
        # Wrap step method to accept [path, band, slot] format
        self._original_step = self.env.step
        self.env.step = self._wrapped_step
        print("✓ Step method wrapped to accept [path, band, slot] format")
        
        # Storage for feature values
        self.feature_samples = {
            'slots_per_path': [],
            'spectrum': {
                band: {
                    'N_FS': [], 'N_FSB': [], 'N_FSB_prime': [],
                    'I_start': [], 'S_first': [], 'S_FSB': [],
                } for band in range(env.num_bands)
            },
            'link': {
                band: {
                    'utilization': [], 'fragmentation': [], 'connections_score': [],
                    'active_connections': [], 'osnr_margin': [],
                    'available_slots_ratio': [], 'available_blocks': [],
                    'avg_block_size_ratio': [], 'largest_block_ratio': [],
                } for band in range(env.num_bands)
            },
            'spans_score': [],
        }
        
        self.stats = None
    
    def _wrapped_step(self, action):
        """
        Wrapper that accepts [path, band, slot] format for heuristic.
        """
        if isinstance(action, (list, tuple, np.ndarray)):
            # Tuple format: call parent RMSAEnv.step
            from optical_rl_gym.envs import RMSAEnv
            return RMSAEnv.step(self.env, action)
        else:
            # Flat action: use original DeepRMSAEnv.step
            return self._original_step(action)
    
    def collect(self, num_samples: int = 2000, policy: str = 'heuristic', verbose: bool = True):
        """Collect feature statistics"""
        
        if verbose:
            print("\n" + "="*80)
            print(f"COLLECTING OBSERVATION STATISTICS ({num_samples} samples)")
            print("="*80)
            print(f"Topology: {self.env.topology.number_of_nodes()} nodes, "
                  f"{self.env.topology.number_of_edges()} edges")
            print(f"Number of bands: {self.env.num_bands}")
            print(f"K-paths: {self.env.k_paths}")
            print(f"Policy: {policy}")
            print("="*80 + "\n")
        
        self.env.reset(only_episode_counters=False)
        
        samples_collected = 0
        services_accepted = 0
        services_rejected = 0
        
        while samples_collected < num_samples:
            self._collect_features()
            
            # Get action
            if policy == 'heuristic':
                action = self._get_heuristic_action()
            else:
                action = self._get_random_action()
            
            # Step environment
            _, _, done, _ = self.env.step(action)
            
            # Track statistics
            if self.env.current_service.accepted:
                services_accepted += 1
            else:
                services_rejected += 1
            
            samples_collected += 1
            
            # Progress update
            if verbose and samples_collected % 200 == 0:
                acceptance_rate = services_accepted / samples_collected * 100
                print(f"Progress: {samples_collected:4d}/{num_samples} | "
                      f"Accepted: {services_accepted:4d} ({acceptance_rate:5.1f}%) | "
                      f"Rejected: {services_rejected:4d}")
            
            if done:
                self.env.reset(only_episode_counters=False)
        
        self.stats = self._compute_statistics()
        
        if verbose:
            print("\n" + "="*80)
            print("COLLECTION COMPLETE")
            print("="*80)
            print(f"Total samples collected: {samples_collected}")
            print(f"Services accepted: {services_accepted} ({services_accepted/samples_collected*100:.1f}%)")
            print(f"Services rejected: {services_rejected} ({services_rejected/samples_collected*100:.1f}%)")
            print("="*80 + "\n")
        
        return self.stats
    
    def _get_heuristic_action(self):
        """Get heuristic action in [path, band, slot] format"""
        from optical_rl_gym.envs.rmsa_env import shortest_available_path_first_fit_exhaustive
        
        path, band, initial_slot = shortest_available_path_first_fit_exhaustive(self.env)
        return [path, band, initial_slot]
    
    def _get_random_action(self):
        """Get random action"""
        return self.env.action_space.sample()
    
    def _collect_features(self):
        """Collect all feature values from current observation state"""
        src = self.env.current_service.source
        dst = self.env.current_service.destination
        paths = self.env.k_shortest_paths[(src, dst)]
        
        # 1. Slots per path
        for path in paths:
            slots = self.env.get_number_slots(path, self.env.num_bands, 0, self.env.modulations)
            if slots > 0:
                self.feature_samples['slots_per_path'].append(slots)
        
        # 2. Spectrum distribution features
        for path_idx, path in enumerate(paths):
            for band in range(self.env.num_bands):
                available_slots = self.env.get_available_slots(path, band)
                num_slots = self.env.get_number_slots(path, self.env.num_bands, band, self.env.modulations)
                initial_indices, lengths = self.env.get_available_blocks(
                    path_idx, self.env.num_bands, band, self.env.modulations
                )
                
                N_FS = np.sum(available_slots)
                N_FSB = len(lengths)
                N_FSB_prime = len([l for l in lengths if l >= num_slots]) if num_slots > 0 else 0
                I_start = initial_indices[0] if len(initial_indices) > 0 else -1
                S_first = lengths[0] if len(lengths) > 0 else -1
                S_FSB = np.mean(lengths) if len(lengths) > 0 else 0
                
                self.feature_samples['spectrum'][band]['N_FS'].append(N_FS)
                self.feature_samples['spectrum'][band]['N_FSB'].append(N_FSB)
                self.feature_samples['spectrum'][band]['N_FSB_prime'].append(N_FSB_prime)
                
                if I_start >= 0:
                    self.feature_samples['spectrum'][band]['I_start'].append(I_start)
                if S_first >= 0:
                    self.feature_samples['spectrum'][band]['S_first'].append(S_first)
                if S_FSB > 0:
                    self.feature_samples['spectrum'][band]['S_FSB'].append(S_FSB)
        
        # 3. Link features (uses DeepRMSAEnv methods)
        for node1, node2 in self.env.topology.edges():
            link_idx = self.env.topology[node1][node2]["index"]
            
            num_spans = self.env.topology.graph['link_spans'][link_idx]
            max_spans = self.env.max_spans
            spans_score = 1 - (num_spans / max_spans) if max_spans > 0 else 1
            self.feature_samples['spans_score'].append(spans_score)
            
            for band in range(self.env.num_bands):
                link_spectrum = self.env.get_link_available_slots(link_idx, band)  # DeepRMSAEnv method
                band_size = self.env.band_sizes[band]
                
                blocks = self._get_blocks(link_spectrum)
                N_FS = np.sum(link_spectrum)
                N_FSB = len(blocks)
                
                active_connections, avg_osnr_margin = self.env.count_active_connections_osnr_margin(link_idx, band)
                
                utilization = 1 - (N_FS / band_size)
                fragmentation = self.env.calculate_entropy_fragmentation(link_spectrum)
                max_connections_band = self.env.max_connections[band]
                connections_score = 1 - (active_connections / max_connections_band) if max_connections_band > 0 else 1
                available_slots_ratio = N_FS / band_size
                avg_block_size_ratio = (np.mean(blocks) / band_size) if blocks else 0
                largest_block_ratio = (max(blocks) / band_size) if blocks else 0
                
                self.feature_samples['link'][band]['utilization'].append(utilization)
                self.feature_samples['link'][band]['fragmentation'].append(fragmentation)
                self.feature_samples['link'][band]['connections_score'].append(connections_score)
                self.feature_samples['link'][band]['active_connections'].append(active_connections)
                
                if avg_osnr_margin != 0:
                    self.feature_samples['link'][band]['osnr_margin'].append(avg_osnr_margin)
                
                self.feature_samples['link'][band]['available_slots_ratio'].append(available_slots_ratio)
                self.feature_samples['link'][band]['available_blocks'].append(N_FSB)
                self.feature_samples['link'][band]['avg_block_size_ratio'].append(avg_block_size_ratio)
                self.feature_samples['link'][band]['largest_block_ratio'].append(largest_block_ratio)
    
    def _get_blocks(self, spectrum):
        """Extract contiguous blocks from spectrum"""
        blocks = []
        current_block = 0
        for slot in spectrum:
            if slot == 1:
                current_block += 1
            elif current_block > 0:
                blocks.append(current_block)
                current_block = 0
        if current_block > 0:
            blocks.append(current_block)
        return blocks
    
    def _compute_statistics(self) -> Dict:
        """Compute statistics from samples"""
        stats = {
            'metadata': {
                'num_bands': self.env.num_bands,
                'k_paths': self.env.k_paths,
                'num_nodes': self.env.topology.number_of_nodes(),
                'num_edges': self.env.topology.number_of_edges(),
                'band_sizes': self.env.band_sizes,
            }
        }
        
        if self.feature_samples['slots_per_path']:
            stats['slots_per_path'] = self._compute_feature_stats(self.feature_samples['slots_per_path'])
        
        stats['spectrum'] = {}
        for band in range(self.env.num_bands):
            band_name = self.env.BAND_CONFIG[band]['name']
            stats['spectrum'][f'band_{band}'] = {'name': band_name}
            
            for feature_name, samples in self.feature_samples['spectrum'][band].items():
                if samples:
                    stats['spectrum'][f'band_{band}'][feature_name] = self._compute_feature_stats(samples)
        
        stats['link'] = {}
        for band in range(self.env.num_bands):
            band_name = self.env.BAND_CONFIG[band]['name']
            stats['link'][f'band_{band}'] = {'name': band_name}
            
            for feature_name, samples in self.feature_samples['link'][band].items():
                if samples:
                    stats['link'][f'band_{band}'][feature_name] = self._compute_feature_stats(samples)
        
        if self.feature_samples['spans_score']:
            stats['spans_score'] = self._compute_feature_stats(self.feature_samples['spans_score'])
        
        return stats
    
    def _compute_feature_stats(self, samples: List[float]) -> Dict:
        """Compute comprehensive statistics"""
        samples = np.array(samples)
        samples = samples[np.isfinite(samples)]
        
        if len(samples) == 0:
            return {
                'count': 0, 'min': 0.0, 'max': 0.0, 'mean': 0.0, 'std': 0.0, 'median': 0.0,
                'p01': 0.0, 'p05': 0.0, 'p10': 0.0, 'p25': 0.0,
                'p75': 0.0, 'p90': 0.0, 'p95': 0.0, 'p99': 0.0
            }
        
        return {
            'count': int(len(samples)),
            'min': float(np.min(samples)),
            'max': float(np.max(samples)),
            'mean': float(np.mean(samples)),
            'std': float(np.std(samples)),
            'median': float(np.median(samples)),
            'p01': float(np.percentile(samples, 1)),
            'p05': float(np.percentile(samples, 5)),
            'p10': float(np.percentile(samples, 10)),
            'p25': float(np.percentile(samples, 25)),
            'p75': float(np.percentile(samples, 75)),
            'p90': float(np.percentile(samples, 90)),
            'p95': float(np.percentile(samples, 95)),
            'p99': float(np.percentile(samples, 99))
        }
    
    # Keep your existing print_statistics, save_statistics, generate_normalization_code methods
    def print_statistics(self):
        """Print statistics in a readable format"""
        if self.stats is None:
            print("No statistics collected yet. Run collect() first.")
            return
        
        print("\n" + "="*80)
        print("OBSERVATION FEATURE STATISTICS")
        print("="*80)
        
        # Metadata
        meta = self.stats['metadata']
        print("\nNetwork Configuration:")
        print(f"  Nodes: {meta['num_nodes']}")
        print(f"  Edges: {meta['num_edges']}")
        print(f"  Bands: {meta['num_bands']}")
        print(f"  K-paths: {meta['k_paths']}")
        print(f"  Band sizes: {meta['band_sizes']}")
        
        # Slots per path
        if 'slots_per_path' in self.stats:
            print("\n" + "-"*80)
            print("SLOTS PER PATH")
            print("-"*80)
            self._print_feature_stats(self.stats['slots_per_path'])
        
        # Spectrum features (per band)
        if 'spectrum' in self.stats:
            for band_key in sorted(self.stats['spectrum'].keys()):
                band_stats = self.stats['spectrum'][band_key]
                band_name = band_stats.get('name', band_key)
                
                print("\n" + "="*80)
                print(f"SPECTRUM FEATURES - {band_name.upper()}")
                print("="*80)
                
                for feature_name in ['N_FS', 'N_FSB', 'N_FSB_prime', 'I_start', 'S_first', 'S_FSB']:
                    if feature_name in band_stats:
                        print(f"\n{feature_name}:")
                        self._print_feature_stats(band_stats[feature_name], indent=2)
        
        # Link features (per band)
        if 'link' in self.stats:
            for band_key in sorted(self.stats['link'].keys()):
                band_stats = self.stats['link'][band_key]
                band_name = band_stats.get('name', band_key)
                
                print("\n" + "="*80)
                print(f"LINK FEATURES - {band_name.upper()}")
                print("="*80)
                
                feature_names = [
                    'utilization', 'fragmentation', 'connections_score',
                    'active_connections', 'osnr_margin', 'available_slots_ratio',
                    'available_blocks', 'avg_block_size_ratio', 'largest_block_ratio'
                ]
                
                for feature_name in feature_names:
                    if feature_name in band_stats:
                        print(f"\n{feature_name}:")
                        self._print_feature_stats(band_stats[feature_name], indent=2)
        
        # General link features
        if 'spans_score' in self.stats:
            print("\n" + "="*80)
            print("GENERAL LINK FEATURES")
            print("="*80)
            print("\nspans_score:")
            self._print_feature_stats(self.stats['spans_score'], indent=2)
        
        print("\n" + "="*80 + "\n")
    
    def _print_feature_stats(self, stats: Dict, indent: int = 0):
        """Print statistics for a single feature"""
        ind = "  " * indent
        print(f"{ind}Count:       {stats['count']}")
        print(f"{ind}Min:         {stats['min']:.6f}")
        print(f"{ind}Max:         {stats['max']:.6f}")
        print(f"{ind}Mean:        {stats['mean']:.6f}")
        print(f"{ind}Std:         {stats['std']:.6f}")
        print(f"{ind}Median:      {stats['median']:.6f}")
        print(f"{ind}Percentiles:")
        print(f"{ind}  P01:       {stats['p01']:.6f}")
        print(f"{ind}  P05:       {stats['p05']:.6f}")
        print(f"{ind}  P25 (Q1):  {stats['p25']:.6f}")
        print(f"{ind}  P75 (Q3):  {stats['p75']:.6f}")
        print(f"{ind}  P95:       {stats['p95']:.6f}")
        print(f"{ind}  P99:       {stats['p99']:.6f}")
    
    def save_statistics(self, filepath: str, format: str = 'json'):
        """
        Save statistics to file.
        
        Args:
            filepath: Output file path
            format: 'json' or 'pickle'
        """
        if self.stats is None:
            raise ValueError("No statistics to save. Run collect() first.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'json':
            with open(filepath, 'w') as f:
                json.dump(self.stats, f, indent=2)
            print(f"✓ Statistics saved to {filepath} (JSON format)")
        
        elif format == 'pickle':
            with open(filepath, 'wb') as f:
                pickle.dump(self.stats, f)
            print(f"✓ Statistics saved to {filepath} (Pickle format)")
        
        else:
            raise ValueError(f"Unknown format: {format}. Use 'json' or 'pickle'.")
    
    def generate_normalization_code(self, output_file: str = None):
        """
        Generate Python code for normalization based on collected statistics.
        
        Args:
            output_file: Optional file to save the code
        """
        if self.stats is None:
            raise ValueError("No statistics available. Run collect() first.")
        
        code = self._generate_code()
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(code)
            print(f"✓ Normalization code saved to {output_file}")
        else:
            print("\n" + "="*80)
            print("GENERATED NORMALIZATION CODE")
            print("="*80)
            print(code)
            print("="*80 + "\n")
        
        return code
    
    def _generate_code(self) -> str:
        """Generate normalization code based on statistics"""
        code_lines = [
            "# Auto-generated normalization constants",
            "# Generated from observation statistics",
            "",
            "import numpy as np",
            "",
            "class NormalizationConstants:",
            "    \"\"\"Normalization constants for DeepRMSAEnv observation space\"\"\"",
            "    ",
            "    def __init__(self):",
        ]
        
        # Slots per path
        if 'slots_per_path' in self.stats:
            s = self.stats['slots_per_path']
            code_lines.extend([
                "        # Slots per path",
                f"        self.slots_per_path_min = {s['min']:.6f}",
                f"        self.slots_per_path_max = {s['max']:.6f}",
                f"        self.slots_per_path_p01 = {s['p01']:.6f}",
                f"        self.slots_per_path_p99 = {s['p99']:.6f}",
                "",
            ])
        
        # Spectrum features
        code_lines.append("        # Spectrum features per band")
        code_lines.append("        self.spectrum = {}")
        
        for band in range(self.env.num_bands):
            band_key = f'band_{band}'
            if band_key in self.stats.get('spectrum', {}):
                band_stats = self.stats['spectrum'][band_key]
                code_lines.append(f"        self.spectrum[{band}] = {{}}")
                
                for feature_name in ['N_FS', 'N_FSB', 'N_FSB_prime', 'I_start', 'S_first', 'S_FSB']:
                    if feature_name in band_stats:
                        s = band_stats[feature_name]
                        code_lines.extend([
                            f"        self.spectrum[{band}]['{feature_name}'] = {{",
                            f"            'min': {s['min']:.6f}, 'max': {s['max']:.6f},",
                            f"            'p01': {s['p01']:.6f}, 'p99': {s['p99']:.6f}",
                            f"        }}"
                        ])
        
        code_lines.append("")
        
        # Link features
        code_lines.append("        # Link features per band")
        code_lines.append("        self.link = {}")
        
        for band in range(self.env.num_bands):
            band_key = f'band_{band}'
            if band_key in self.stats.get('link', {}):
                band_stats = self.stats['link'][band_key]
                code_lines.append(f"        self.link[{band}] = {{}}")
                
                feature_names = [
                    'utilization', 'fragmentation', 'connections_score',
                    'active_connections', 'osnr_margin', 'available_slots_ratio',
                    'available_blocks', 'avg_block_size_ratio', 'largest_block_ratio'
                ]
                
                for feature_name in feature_names:
                    if feature_name in band_stats:
                        s = band_stats[feature_name]
                        code_lines.extend([
                            f"        self.link[{band}]['{feature_name}'] = {{",
                            f"            'min': {s['min']:.6f}, 'max': {s['max']:.6f},",
                            f"            'p01': {s['p01']:.6f}, 'p99': {s['p99']:.6f}",
                            f"        }}"
                        ])
        
        code_lines.append("")
        
        # General features
        if 'spans_score' in self.stats:
            s = self.stats['spans_score']
            code_lines.extend([
                "        # General link features",
                f"        self.spans_score_min = {s['min']:.6f}",
                f"        self.spans_score_max = {s['max']:.6f}",
                f"        self.spans_score_p01 = {s['p01']:.6f}",
                f"        self.spans_score_p99 = {s['p99']:.6f}",
                "",
            ])
        
        # Add normalization methods
        code_lines.extend([
            "    def normalize_minmax(self, value, feature_min, feature_max):",
            "        \"\"\"Min-max normalization to [0, 1]\"\"\"",
            "        if feature_max == feature_min:",
            "            return 0.0",
            "        normalized = (value - feature_min) / (feature_max - feature_min)",
            "        return np.clip(normalized, 0, 1)",
            "",
            "    def normalize_percentile(self, value, p01, p99):",
            "        \"\"\"Percentile-based normalization (robust to outliers)\"\"\"",
            "        if p99 == p01:",
            "            return 0.0",
            "        normalized = (value - p01) / (p99 - p01)",
            "        return np.clip(normalized, 0, 1)",
        ])
        
        return "\n".join(code_lines)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topology', type=str, default='nsfnet')
    parser.add_argument('--samples', type=int, default=2000)
    parser.add_argument('--policy', type=str, default='heuristic')
    parser.add_argument('--num-bands', type=int, default=2)
    parser.add_argument('--k-paths', type=int, default=5)
    parser.add_argument('--output', type=str, default='observation_stats.json')
    parser.add_argument('--generate-code', action='store_true')
    parser.add_argument('--code-output', type=str, default='normalization_constants.py')
    
    args = parser.parse_args()
    
    # Load topology
    topology_name = 'nsfnet_chen'
    k_paths = 5
    with open(f'topologies/{topology_name}_{k_paths}-paths_new.h5', 'rb') as f:
        topology = pickle.load(f)
    
    # Create DeepRMSAEnv (has all the methods we need)
    print("\nCreating environment...")
    env = DeepRMSAEnv(
        num_bands=args.num_bands,
        topology=topology,
        episode_length=500,
        mean_service_holding_time=50.0,
        mean_service_inter_arrival_time=0.1,
        k_paths=args.k_paths,
        allow_rejection=False,
    )
    print("✓ Environment created (DeepRMSAEnv)")
    
    # Collect statistics
    collector = ObservationStatisticsCollector(env)
    stats = collector.collect(
        num_samples=args.samples,
        policy=args.policy,
        verbose=True
    )
    
    # Save results
    collector.save_statistics(args.output, format='json')
    pickle_path = Path(args.output).with_suffix('.pkl')
    collector.save_statistics(str(pickle_path), format='pickle')
    
    if args.generate_code:
        collector.generate_normalization_code(args.code_output)
    
    print("\n✓ Done!")


if __name__ == '__main__':
    main()