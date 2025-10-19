import copy
import functools
import heapq
import logging
import math
from collections import defaultdict
from typing import Optional, Sequence, Tuple

import gym
import networkx as nx
import numpy as np
import random
from optical_rl_gym.utils import Path, Service
from optical_rl_gym.osnr_calculator import *

from .optical_network_env import OpticalNetworkEnv


class RMSAEnv(OpticalNetworkEnv):

    metadata = {
        "metrics": [
            "service_blocking_rate",
            "episode_service_blocking_rate",
            "bit_rate_blocking_rate",
            "episode_bit_rate_blocking_rate",
        ]
    }

    def __init__(
        self,
        num_bands=None,
        topology: nx.Graph = None,
        episode_length: int = 0,
        load: float = 0,
        mean_service_holding_time: float = 0.0,
        mean_service_inter_arrival_time: float = 0.0,
        bit_rates: Sequence = [50, 200],
        bit_rate_probabilities: Optional[np.array] = None,
        node_request_probabilities: Optional[np.array] = None,
        seed: Optional[int] = None,
        allow_rejection: bool = False,
        reset: bool = True,
        channel_width: float = 12.5e9,
        k_paths=5,
        
    ):
        super().__init__(
            topology,
            episode_length=episode_length,
            #load=mean_service_holding_time / mean_service_inter_arrival_time,
            load=load,
            mean_service_holding_time=mean_service_holding_time,
            node_request_probabilities=node_request_probabilities,
            seed=seed,
            allow_rejection=allow_rejection,
            channel_width=channel_width,
            k_paths=k_paths
        )
    
      
       
        self.physical_params = PhysicalParameters() # for using PhysicalParameters data class
        # Initialize OSNR calculator
        self.osnr_calculator = OSNRCalculator()
        self.num_bands = num_bands
        # specific attributes for elastic optical networks

        self.episode_services_processed = 0
        self.episode_services_accepted = 0
        self.max_spans = max(len(self.topology[node1][node2]["link"].spans) 
                for node1, node2 in self.topology.edges())


        self.max_bit_rate = max(bit_rates)
        self.min_bit_rate = min(bit_rates)

        #bit error rate (BER) of 10−3 are 9 dB, 12dB, 16 dB, and 18.6 dB,
        self.OSNR_th ={
            'PM_BPSK': 9,
            'PM_QPSK': 12,
            'PM_8QAM': 16,
            'PM_16QAM': 18.6
        }


        self.BAND_CONFIG = {
            0: {  # C-band (ITU-T G.694.1)
                'name': 'C-band',
                'num_slots': 100,
                'start_freq': 191.7e12,  # Hz (191.7 THz)
                'end_freq': 196.0e12,    # Hz (196 THz)
                'slot_offset': 0
            },
            1: {  # L-band (ITU-T G.694.1)
                'name': 'L-band', 
                'num_slots': 156,
                'start_freq': 185.7e12,  # Hz (185.7 THz)
                'end_freq': 191.7e12,    # Hz (191.7 THz)
                'slot_offset': 100
            }
        }
        
        
        # Total slots when using different band configurations
        self.TOTAL_SLOTS_CONFIG = {
            1: self.BAND_CONFIG[0]['num_slots'],  # Single band (C-band only): 100 slots
            2: self.BAND_CONFIG[0]['num_slots'] + self.BAND_CONFIG[1]['num_slots']  # Multi-band (C+L): 256 slots
        }

        # Initialize band frequency dictionary from configuration
        self.band_frequencies = {
            band_id: {
                'start': config['start_freq'],
                'end': config['end_freq']
            }
            for band_id, config in self.BAND_CONFIG.items() if band_id < self.num_bands
        }

        # Set number of spectrum resources based on band configuration
        self.num_spectrum_resources = self.TOTAL_SLOTS_CONFIG.get(
            self.num_bands, 
            self.BAND_CONFIG[0]['num_slots']  # Default to C-band only
        )

        print("\n=== BAND CONFIGURATION DEBUG ===")
        for band_id, config in self.BAND_CONFIG.items():
            print(f"Band {band_id} ({config['name']}):")
            print(f"  start_freq: {config['start_freq']/1e12:.6f} THz")
            print(f"  end_freq: {config['end_freq']/1e12:.6f} THz")
            print(f"  num_slots: {config['num_slots']}")
            print(f"  slot_offset: {config['slot_offset']}")

        print("\n=== BAND FREQUENCIES DICT ===")
        for band_id, freqs in self.band_frequencies.items():
            print(f"Band {band_id}:")
            print(f"  start: {freqs['start']/1e12:.6f} THz")
            print(f"  end: {freqs['end']/1e12:.6f} THz")
        print("================================\n")

        
        

        self.spectrum_usage = np.zeros(
            (self.topology.number_of_edges() * self.num_bands, self.num_spectrum_resources), dtype=int
        )
        # matrix to store the spectrum allocation
        self.spectrum_slots_allocation = np.full(
            (self.topology.number_of_edges() * self.num_bands, self.num_spectrum_resources),
            fill_value=-1,
            dtype=int,
        )

        # do we allow proactive rejection or not?
        self.reject_action = 1 if allow_rejection else 0

        # defining the observation and action spaces
        self.actions_output = np.zeros((self.k_paths + 1, 
                                        self.num_bands + 1,
                                        self.num_spectrum_resources + 1), dtype=int
        )
        self.episode_actions_output = np.zeros(
            (self.k_paths + 1, self.num_bands + 1, self.num_spectrum_resources + 1), dtype=int
        )
        self.actions_taken = np.zeros((self.k_paths + 1, self.num_bands + 1, self.num_spectrum_resources + 1), dtype=int)
        
        self.episode_actions_taken = np.zeros((self.k_paths + 1, self.num_bands + 1, self.num_spectrum_resources + 1), dtype=int)
        
        self.action_space = gym.spaces.MultiDiscrete(
            (
                self.k_paths + self.reject_action,
                self.num_bands + self.reject_action,
                self.num_spectrum_resources + self.reject_action,
            )
        )
        self.observation_space = gym.spaces.Dict(
            {
                "topology": gym.spaces.Discrete(10),
                "current_service": gym.spaces.Discrete(10),
            }
        )
        self.action_space.seed(self.rand_seed)
        self.observation_space.seed(self.rand_seed)

        self.logger = logging.getLogger("rmsaenv")
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.warning(
                "Logging is enabled for DEBUG which generates a large number of messages. "
                "Set it to INFO if DEBUG is not necessary."
            )
        self._new_service = False
        if reset:
            self.reset(only_episode_counters=False)

    #Modluation format
        #[BPSK, QPSK, 8QAM, 16QAM]
    capacity = [50, 100, 150, 200]
    modulations = list()
    modulations.append({'modulation': 'PM_BPSK', 'capacity': capacity[0], 'max_reach': 40000})
    modulations.append({'modulation': 'PM_QPSK', 'capacity': capacity[1], 'max_reach': 2000})
    modulations.append({'modulation': 'PM_8QAM', 'capacity': capacity[2], 'max_reach': 1000})
    modulations.append({'modulation': 'PM_16QAM', 'capacity': capacity[3], 'max_reach': 500})

    def _calculate_center_frequency_old(self, service: Service) -> float:
        """
        Calculate center frequency using local slots considering slot center offset.
        """
        # FIX 1: Get band offset and convert to relative slots
        band_config = self.BAND_CONFIG[service.band]
        slot_offset = band_config['slot_offset']
        
        # Convert absolute slots to relative (within band)
        relative_start_slot = service.initial_slot - slot_offset
        relative_end_slot = relative_start_slot + service.number_slots - 1
        
        # Compute relative center slot index (fractional)
        relative_center_slot = (relative_start_slot + relative_end_slot) / 2.0
        
        band_base_frequency = self.band_frequencies[service.band]['start']
 
        
        # Add half slot width offset to get center frequency within slot 
        center_freq = band_base_frequency + (relative_center_slot + 0.5) * self.channel_width
        
        # Validation
        band_end_frequency = self.band_frequencies[service.band]['end']
        if not (band_base_frequency <= center_freq <= band_end_frequency):
            self.logger.warning(
                f"Service {service.service_id} center frequency {center_freq/1e12:.3f} THz "
                f"outside band {service.band} range "
                f"[{band_base_frequency/1e12:.3f}, {band_end_frequency/1e12:.3f}] THz"
            )
        
        return center_freq

    def _calculate_center_frequency(self, service: Service) -> float:
        """
        Calculate center frequency using local slots considering slot center offset.
        """
        # Get band configuration
        band_config = self.BAND_CONFIG[service.band]
        slot_offset = band_config['slot_offset']
        
        # Convert absolute slots to relative (within band)
        relative_start_slot = service.initial_slot - slot_offset
        relative_end_slot = relative_start_slot + service.number_slots - 1
        
        # Compute relative center slot index (fractional)
        relative_center_slot = (relative_start_slot + relative_end_slot) / 2.0
        
        band_base_frequency = self.band_frequencies[service.band]['start']
        slot_width_hz = self.channel_width  # 12.5e9 Hz
        
        # DEBUG PRINTS
        # print(f"\n=== CENTER FREQUENCY DEBUG (Service {service.service_id}) ===")
        # print(f"Band: {service.band}")
        # print(f"service.initial_slot (absolute): {service.initial_slot}")
        # print(f"service.number_slots: {service.number_slots}")
        # print(f"slot_offset: {slot_offset}")
        # print(f"relative_start_slot: {relative_start_slot}")
        # print(f"relative_end_slot: {relative_end_slot}")
        # print(f"relative_center_slot: {relative_center_slot}")
        # print(f"band_base_frequency: {band_base_frequency/1e12:.6f} THz")
        # print(f"slot_width_hz: {slot_width_hz/1e9:.3f} Hz")
        
        # Add half slot width offset to get center frequency within slot 
        center_freq = band_base_frequency + (relative_center_slot + 0.5) * slot_width_hz
        
        # print(f"Calculation: {band_base_frequency/1e12:.6f} + ({relative_center_slot} + 0.5) * {slot_width_hz/1e9:.3f}e9")
        # print(f"center_freq: {center_freq/1e12:.6f} THz")
        # print(f"============================================\n")
        
        # Validation
        band_end_frequency = self.band_frequencies[service.band]['end']
        if not (band_base_frequency <= center_freq <= band_end_frequency):
            self.logger.warning(
                f"Service {service.service_id} center frequency {center_freq/1e12:.3f} THz "
                f"outside band {service.band} range "
                f"[{band_base_frequency/1e12:.3f}, {band_end_frequency/1e12:.3f}] THz"
            )
        
        return center_freq



    # Add this method to calculate average OSNR margins
    def _calculate_avg_osnr_margin(self):
        """
        Calculate the average OSNR margin across all active connections.
        
        Returns:
            float: Average OSNR margin in dB, or 0 if no connections are active
        """
        running_services = self.topology.graph["running_services"]
        
        if not running_services:
            return 0.0
        
        # Calculate current OSNR for all running services
        total_margin = 0.0
        services_with_margin = 0
        
        for service in running_services:
            # Some older services might not have OSNR margin tracked
            if hasattr(service, 'OSNR_margin'):
                total_margin += service.OSNR_margin
                services_with_margin += 1
            else:
                # Recalculate OSNR for services that don't have it stored
                osnr_db = self.osnr_calculator.calculate_osnr(service, self.topology)
                if hasattr(service, 'modulation_format') and service.modulation_format in self.OSNR_th:
                    osnr_threshold = self.OSNR_th[service.modulation_format]
                    margin = osnr_db - osnr_threshold
                    # Store it for future reference
                    service.current_OSNR = osnr_db
                    service.OSNR_th = osnr_threshold
                    service.OSNR_margin = margin
                    
                    total_margin += margin
                    services_with_margin += 1
        
        # Return average margin or 0 if no services had margin data
        return total_margin / services_with_margin if services_with_margin > 0 else 0.0

    # Add this to track OSNR margins per band
    def _calculate_band_osnr_margins(self):
        """
        Calculate the average OSNR margin for each band.
        
        Returns:
            dict: Dictionary with average OSNR margin per band
        """
        running_services = self.topology.graph["running_services"]
        
        if not running_services:
            return {band: 0.0 for band in range(self.num_bands)}
        
        # Initialize counters and sum for each band
        band_margins = {band: 0.0 for band in range(self.num_bands)}
        band_counts = {band: 0 for band in range(self.num_bands)}
        
        for service in running_services:
            if hasattr(service, 'band') and hasattr(service, 'OSNR_margin'):
                band = service.band
                band_margins[band] += service.OSNR_margin
                band_counts[band] += 1
        
        # Calculate averages
        avg_band_margins = {
            band: band_margins[band] / band_counts[band] if band_counts[band] > 0 else 0.0
            for band in range(self.num_bands)
        }
        
        return avg_band_margins


    def step_old(self, action: [int]):
        
        path, band, initial_slot = action[0], action[1], action[2]
        self.actions_output[path, band, initial_slot] += 1
        
        # Start with service rejected
        self.current_service.accepted = False
        
        # Check if action is valid
        if (path < self.k_paths and band < self.num_bands and initial_slot < self.num_spectrum_resources):
            temp_path = self.k_shortest_paths[self.current_service.source, self.current_service.destination][path]
            
            # Check path length constraint
            if temp_path.length <= 4000:
                # Calculate slots needed
                slots = self.get_number_slots(temp_path, self.num_bands, band, self.modulations)
                
                # Check if path is free
                if slots > 0 and self.is_path_free(temp_path, initial_slot, slots, band):
                    # Create temporary service for OSNR checks
                    temp_service = copy.deepcopy(self.current_service)
                    temp_service.bandwidth = slots * self.channel_width  # in Hz
                    temp_service.band = band
                    temp_service.initial_slot = initial_slot
                    temp_service.number_slots = slots
                    temp_service.path = temp_path
                    center_freq=self._calculate_center_frequency(temp_service)
                    temp_service.center_frequency = center_freq
                    
                    # Get modulation format
                    modulation = self.get_modulation_format(temp_path, self.num_bands, band, self.modulations)['modulation']
                    temp_service.modulation_format = modulation
                    
                    # First check OSNR for the new service
                    osnr_db = self.osnr_calculator.calculate_osnr(temp_service, self.topology)
                    
                    if osnr_db >= self.OSNR_th[temp_service.modulation_format]:
                        # Now check if adding this service would affect existing services' OSNR
                        if self._check_existing_services_osnr(temp_path, band, temp_service):
                            # Both new service and existing services maintain acceptable OSNR
                            self.current_service.current_OSNR = osnr_db
                            self.current_service.OSNR_th = self.OSNR_th[temp_service.modulation_format]
                            self.current_service.OSNR_margin = self.current_service.current_OSNR - self.current_service.OSNR_th
                            
                            # Provision the path
                            self._provision_path(temp_path, initial_slot, slots, band, self.current_service.arrival_time)
                            self.current_service.accepted = True
                            self.current_service.modulation_format = modulation
                            self.actions_taken[path, band, initial_slot] += 1
                            self._add_release(self.current_service)
                        else:
                            # Adding this service would degrade existing services' OSNR below threshold
                            if not hasattr(self, "osnr_violation_count"):
                                self.osnr_violation_count = 0
                            self.osnr_violation_count += 1
                            self.logger.debug(f"Service {self.current_service.service_id} rejected: Would affect existing services' OSNR")
                    else:
                        # New service doesn't meet OSNR requirements
                        if not hasattr(self, "osnr_threshold_count"):
                            self.osnr_threshold_count = 0
                        self.osnr_threshold_count += 1
                        self.logger.debug(f"Service {self.current_service.service_id} rejected: OSNR {osnr_db} below threshold {self.OSNR_th[temp_service.modulation_format]}")
        
        # Record rejection if service was not accepted
        if not self.current_service.accepted:
            self.actions_taken[self.k_paths, self.num_bands, self.num_spectrum_resources] += 1
        
        # Add service to history
        self.topology.graph["services"].append(self.current_service)
        
        # Get path for reward calculation
        k_paths = self.k_shortest_paths[self.current_service.source, self.current_service.destination]
        path_selected = k_paths[path] if path < self.k_paths else None
        reward = self.reward(band, path_selected)

        # Calculate OSNR margin metrics
        avg_osnr_margin = self._calculate_avg_osnr_margin()
        band_osnr_margins = self._calculate_band_osnr_margins()
        # Create info dictionary with metrics
        info = {
            "band": band if self.services_accepted else -1,
            "service_blocking_rate": (self.services_processed - self.services_accepted) / self.services_processed,
            "episode_service_blocking_rate": (self.episode_services_processed - self.episode_services_accepted) / self.episode_services_processed,
            "osnr_violation_blocking": getattr(self, "osnr_violation_count", 0) / max(1, self.services_processed),
            "osnr_threshold_blocking": getattr(self, "osnr_threshold_count", 0) / max(1, self.services_processed),
            "avg_osnr_margin": avg_osnr_margin,
            "band_osnr_margins": band_osnr_margins,
        }


   

        self._new_service = False
        self._next_service()
        return (self.observation(), reward, self.episode_services_processed == self.episode_length, info,)
    
    def step(self, action: [int]):
        path, band, initial_slot = action[0], action[1], action[2]
        self.actions_output[path, band, initial_slot] += 1
        
        self.current_service.accepted = False
        
        if (path < self.k_paths and band < self.num_bands and initial_slot < self.num_spectrum_resources):
            temp_path = self.k_shortest_paths[self.current_service.source, self.current_service.destination][path]
            
            if temp_path.length <= 4000:
                slots = self.get_number_slots(temp_path, self.num_bands, band, self.modulations)
                
                if slots > 0 and self.is_path_free(temp_path, initial_slot, slots, band):
                    temp_service = copy.deepcopy(self.current_service)
                    
                    # FIX: Convert relative slot to absolute
                    slot_offset, slot_end = self.get_shift(band)
                    initial_slot_absolute = initial_slot + slot_offset
                    
                    temp_service.bandwidth = slots * self.channel_width
                    temp_service.band = band
                    temp_service.initial_slot = initial_slot_absolute  # ← Use ABSOLUTE
                    temp_service.number_slots = slots
                    temp_service.path = temp_path
                    
                    # Now this will work correctly
                    center_freq = self._calculate_center_frequency(temp_service)
                    temp_service.center_frequency = center_freq
                    
                    modulation = self.get_modulation_format(temp_path, self.num_bands, band, self.modulations)['modulation']
                    temp_service.modulation_format = modulation
                    
                    osnr_db = self.osnr_calculator.calculate_osnr(temp_service, self.topology)
                    
                    if osnr_db >= self.OSNR_th[temp_service.modulation_format]:
                        if self._check_existing_services_osnr(temp_path, band, temp_service):
                            self.current_service.current_OSNR = osnr_db
                            self.current_service.OSNR_th = self.OSNR_th[temp_service.modulation_format]
                            self.current_service.OSNR_margin = self.current_service.current_OSNR - self.current_service.OSNR_th
                            
                            # _provision_path also expects relative slot, so pass the original
                            self._provision_path(temp_path, initial_slot, slots, band, self.current_service.arrival_time)
                            self.current_service.accepted = True
                            self.current_service.modulation_format = modulation
                            self.actions_taken[path, band, initial_slot] += 1
                            self._add_release(self.current_service)
                        else:
                            if not hasattr(self, "osnr_violation_count"):
                                self.osnr_violation_count = 0
                            self.osnr_violation_count += 1
                    else:
                        if not hasattr(self, "osnr_threshold_count"):
                            self.osnr_threshold_count = 0
                        self.osnr_threshold_count += 1
        
        if not self.current_service.accepted:
            self.actions_taken[self.k_paths, self.num_bands, self.num_spectrum_resources] += 1
        
        self.topology.graph["services"].append(self.current_service)
        
        k_paths = self.k_shortest_paths[self.current_service.source, self.current_service.destination]
        path_selected = k_paths[path] if path < self.k_paths else None
        reward = self.reward(band, path_selected)

        avg_osnr_margin = self._calculate_avg_osnr_margin()
        band_osnr_margins = self._calculate_band_osnr_margins()
        
        info = {
            "band": band if self.services_accepted else -1,
            "service_blocking_rate": (self.services_processed - self.services_accepted) / self.services_processed,
            "episode_service_blocking_rate": (self.episode_services_processed - self.episode_services_accepted) / self.episode_services_processed,
            "osnr_violation_blocking": getattr(self, "osnr_violation_count", 0) / max(1, self.services_processed),
            "osnr_threshold_blocking": getattr(self, "osnr_threshold_count", 0) / max(1, self.services_processed),
            "avg_osnr_margin": avg_osnr_margin,
            "band_osnr_margins": band_osnr_margins,
        }

        self._new_service = False
        self._next_service()
        return (self.observation(), reward, self.episode_services_processed == self.episode_length, info,)

    def reward(self, band, path_selected):
        return 1 if self.current_service.accepted else -1

    
    def reset(self, only_episode_counters=True):
        self.episode_services_processed = 0
        self.episode_services_accepted = 0
        self.episode_actions_output = np.zeros(
            (
                self.k_paths + self.reject_action,
                self.num_bands + self.reject_action,
                self.num_spectrum_resources + self.reject_action,
            ),
            dtype=int,
        )
        self.episode_actions_taken = np.zeros(
            (
                self.k_paths + self.reject_action,
                self.num_bands + self.reject_action,
                self.num_spectrum_resources + self.reject_action,
            ),
            dtype=int,
        )

        if only_episode_counters:
            if self._new_service:
                # initializing episode counters
                # note that when the environment is reset, the current service remains the same and should be accounted for
                self.episode_services_processed += 1
              
            return self.observation()
        super().reset()

        num_edges = self.topology.number_of_edges()
        self.topology.graph["available_slots"] = np.ones((self.topology.number_of_edges() * self.num_bands, self.num_spectrum_resources), dtype=int)
        self.spectrum_slots_allocation = np.full((self.topology.number_of_edges() * self.num_bands, self.num_spectrum_resources),fill_value=-1, dtype=int,)

        # Reset band usage tracking
        self.fs_time_usage = np.zeros((num_edges, self.num_bands, self.num_spectrum_resources))
        self.last_update_time = self.current_time
        self.band_usage_time = np.zeros(self.num_bands)
        self.band_usage_counter = np.zeros(self.num_bands, dtype=np.int32)

        self._new_service = False
        self._next_service()
        return self.observation()

    def render(self, mode="human"):
        return
    

    def _check_existing_services_osnr(self, path: Path, band: int, new_service: Service) -> bool:
        """
        Check if adding the new service would affect the OSNR of existing services on the same path.
        
        Args:
            path: The path for the new service
            band: The band for the new service
            new_service: The new service to be added
            
        Returns:
            bool: True if all existing services maintain acceptable OSNR, False otherwise
        """
        # Get all services that share at least one link with the new service path
        affected_services = []
        
        # Extract the links from the new service path
        new_path_links = [(path.node_list[i], path.node_list[i+1]) 
                        for i in range(len(path.node_list)-1)]
        
        # Get all running services from the topology
        running_services = self.topology.graph["running_services"]
        
        # For each running service, check if it shares links with the new service
        for service in running_services:
            service_path_links = [(service.path.node_list[i], service.path.node_list[i+1]) 
                                for i in range(len(service.path.node_list)-1)]
            
            # Check for common links (intersection)
            common_links = set(new_path_links).intersection(set(service_path_links))
            
            if common_links:
                affected_services.append(service)
        
        # If no services are affected, return True
        if not affected_services:
            return True
        
        # Temporarily add the new service to the topology to simulate its effect
        # First, create a copy of the current services list
        original_services = self.topology.graph["running_services"].copy()
        
        # Then add the new service to the list
        self.topology.graph["running_services"].append(new_service)
        
        # Check OSNR for all affected services
        all_osnr_ok = True
        new_osnr_values = []  # Dictionary to store new OSNR values for affected services
        for service in affected_services:
            # Calculate the new OSNR with the added service
            osnr_db = self.osnr_calculator.calculate_osnr(service, self.topology)
            new_osnr_values.append((service, osnr_db))
            
            # Check if OSNR is still above threshold
            if osnr_db < self.OSNR_th[service.modulation_format]:
                all_osnr_ok = False
                break

        # If all services maintain acceptable OSNR, update their OSNR values
        if all_osnr_ok:
            for service, osnr_db in new_osnr_values:
                service.current_OSNR = osnr_db
                service.OSNR_margin = osnr_db - self.OSNR_th[service.modulation_format]
                # Log the update for debugging if needed
                self.logger.debug(f"Updated Service {service.service_id} OSNR: {osnr_db} dB, " 
                                f"Margin: {service.OSNR_margin} dB")
        
        # Restore the original services list
        self.topology.graph["running_services"] = original_services
        
        return all_osnr_ok


    def _provision_path(self, path: Path, initial_slot: int, number_slots: int, band: int, at):
        """
        Provision spectrum resources along a path.
        
        Args:
            path: Path object
            initial_slot: Initial slot index (WITHOUT band offset, relative to band start)
            number_slots: Number of slots to allocate
            band: Band index
            at: Arrival time
        """

        # Validate path is free
        if not self.is_path_free(path, initial_slot, number_slots, band):
            raise ValueError("Path doesn't have enough capacity")

        # Get band offset and convert to absolute slot index
        slot_offset, slot_end = self.get_shift(band)
        initial_slot_absolute = initial_slot + slot_offset
        
        # Validate allocation is within band boundaries
        if initial_slot_absolute + number_slots > slot_end:
            raise ValueError(f"Allocation exceeds band {band} boundaries")

        num_edges = self.topology.number_of_edges()
        band_offset_multiplier = num_edges * band
        current_service = self.current_service
        available_slots = self.topology.graph["available_slots"]
        path_nodes = path.node_list
        
        # Allocate spectrum on each link
        for i in range(len(path_nodes) - 1):
            node1, node2 = path_nodes[i], path_nodes[i + 1]
            link = self.topology[node1][node2]
            link_idx = link["index"]
            spectrum_idx = link_idx + band_offset_multiplier
            
            # Mark slots as occupied
            available_slots[
                spectrum_idx,
                initial_slot_absolute : initial_slot_absolute + number_slots
            ] = 0
            
            # Record service ID in allocation matrix
            self.spectrum_slots_allocation[
                spectrum_idx,
                initial_slot_absolute : initial_slot_absolute + number_slots
            ] = current_service.service_id
            
            # Update link service lists
            link["services"].append(current_service)
            link["running_services"].append(current_service)
        
        # Update service and network information
        self.topology.graph["running_services"].append(current_service)
        current_service.path = path
        current_service.band = band
        current_service.initial_slot = initial_slot_absolute  # Store WITH offset
        current_service.number_slots = number_slots
        current_service.bandwidth = number_slots * self.channel_width  # in Hz
        center_freq=self._calculate_center_frequency(current_service)
        current_service.center_frequency = center_freq
        
        # Update counters
        self.services_accepted += 1
        self.episode_services_accepted += 1

    def _release_path(self, service: Service):
        """
        Release spectrum resources when a service terminates.
        
        Args:
            service: Service object to release
        """
        num_edges = self.topology.number_of_edges()
        band_offset_multiplier = num_edges * service.band

        for i in range(len(service.path.node_list) - 1):
            node1, node2 = service.path.node_list[i], service.path.node_list[i + 1]
            link_idx = self.topology[node1][node2]["index"]
            spectrum_idx = link_idx + band_offset_multiplier
            
            # Release spectrum (service.initial_slot is already absolute/shifted)
            self.topology.graph["available_slots"][
                spectrum_idx,
                service.initial_slot : service.initial_slot + service.number_slots
            ] = 1
            
            # Clear allocation
            self.spectrum_slots_allocation[
                spectrum_idx,
                service.initial_slot : service.initial_slot + service.number_slots
            ] = -1
            
            # Update service lists
            self.topology[node1][node2]["running_services"].remove(service)
            
        self.topology.graph["running_services"].remove(service)
        self.band_usage_counter[service.band] -= 1

    def _next_service(self):
        if self._new_service:
            return
        at = self.current_time + self.rng.expovariate(1 / self.mean_service_inter_arrival_time)
        self.current_time = at

        ht = self.rng.expovariate(1 / self.mean_service_holding_time)
        src, src_id, dst, dst_id = self._get_node_pair()

        # generate the bit rate according to the selection adopted
        
        bit_rate = self.rng.uniform(self.min_bit_rate, self.max_bit_rate)
       


        self.current_service = Service(
            self.episode_services_processed,
            src,
            src_id,
            destination=dst,
            destination_id=dst_id,
            arrival_time=at,
            holding_time=ht,
            bit_rate=bit_rate,
        )
        self._new_service = True

        self.services_processed += 1
        self.episode_services_processed += 1

        # registering statistics about the bit rate requested
        #self.bit_rate_requested += self.current_service.bit_rate
        #self.episode_bit_rate_requested += self.current_service.bit_rate

        # release connections up to this point
        while len(self._events) > 0:
            (time, service_to_release) = heapq.heappop(self._events)
            if time <= self.current_time:
                self._release_path(service_to_release)
            else:  # release is not to be processed yet
                self._add_release(service_to_release)  # puts service back in the queue
                break  # breaks the loop

    # def _get_path_slot_id(self, action: int) -> Tuple[int, int]:
    #     """
    #     Decodes the single action index into the path index and the slot index to be used.

    #     :param action: the single action index
    #     :return: path index and initial slot index encoded in the action
    #     """
    #     path = int(action / self.num_spectrum_resources)
    #     initial_slot = action % self.num_spectrum_resources
    #     return path, initial_slot

    
    def get_shift(self, band):
        """
        Get the slot offset and range for a given band.
        
        Args:
            band: Band index (0 for C-band, 1 for L-band)
            
        Returns:
            tuple: (slot_offset, slot_end) where
                   - slot_offset: Starting index for this band in global slot array
                   - slot_end: Ending index (exclusive) for this band in global slot array
        """
        if band not in self.BAND_CONFIG:
            raise ValueError(f"Invalid band: {band}. Must be in {list(self.BAND_CONFIG.keys())}")
        
        band_config = self.BAND_CONFIG[band]
        slot_offset = band_config['slot_offset']
        slot_end = slot_offset + band_config['num_slots']
        
        return slot_offset, slot_end


    def is_path_free(self, path: Path, initial_slot: int, number_slots: int, band: int) -> bool:
        """
        Check if a path has enough free spectrum slots for the service.
        
        Args:
            path: Path object containing node list
            initial_slot: Initial slot index (WITHOUT band offset, relative to band start)
            number_slots: Number of consecutive slots needed
            band: Band index
            
        Returns:
            bool: True if path is free, False otherwise
        """
        # Get band offset and validate
        slot_offset, slot_end = self.get_shift(band)
        
        # Convert relative slot to absolute (shifted) slot
        initial_slot_absolute = initial_slot + slot_offset
        
        # Check if allocation would exceed band boundaries
        if initial_slot_absolute + number_slots > slot_end:
            return False
        
        # Check spectrum availability on each link in the path
        num_edges = self.topology.number_of_edges()
        band_offset_multiplier = num_edges * band
        
        for i in range(len(path.node_list) - 1):
            node1, node2 = path.node_list[i], path.node_list[i + 1]
            link_idx = self.topology[node1][node2]["index"]
            spectrum_idx = link_idx + band_offset_multiplier
            
            # Check if any slot in the range is occupied (value = 0)
            if np.any(
                self.topology.graph["available_slots"][
                    spectrum_idx,
                    initial_slot_absolute : initial_slot_absolute + number_slots
                ] == 0
            ):
                return False
        
        return True


    def get_available_slots(self, path: Path, band: int):
        """
        Get available slots along a path for a specific band.
        
        Args:
            path: Path object
            band: Band index
            
        Returns:
            np.array: Array of available slots (1=free, 0=occupied) for this band
        """
        slot_offset, slot_end = self.get_shift(band)
        num_edges = self.topology.number_of_edges()
        band_offset_multiplier = num_edges * band
        
        # Get indices for all links in the path for this band
        link_indices = [
            self.topology[path.node_list[i]][path.node_list[i + 1]]['index'] + band_offset_multiplier
            for i in range(len(path.node_list) - 1)
        ]
        
        # Get available slots for this band's range only
        available_slots = functools.reduce(
            np.multiply,
            self.topology.graph["available_slots"][link_indices, slot_offset:slot_end]
        )
        
        return available_slots

    def rle(inarray):
        """run length encoding. Partial credit to R rle function.
        Multi datatype arrays catered for including non Numpy
        returns: tuple (runlengths, startpositions, values)"""
        # from: https://stackoverflow.com/questions/1066758/find-length-of-sequences-of-identical-values-in-a-numpy-array-run-length-encodi
        ia = np.asarray(inarray)  # force numpy
        n = len(ia)
        if n == 0:
            return (None, None, None)
        else:
            y = np.array(ia[1:] != ia[:-1])  # pairwise unequal (string safe)
            i = np.append(np.where(y), n - 1)  # must include last element posi
            z = np.diff(np.append(-1, i))  # run lengths
            p = np.cumsum(np.append(0, z))[:-1]  # positions
            return p, ia[i], z

    def get_available_blocks(self, path, num_bands, band, modulations):
        # get available slots across the whole path
        # 1 if slot is available across all the links
        # zero if not
        available_slots = self.get_available_slots(
            self.k_shortest_paths[
                self.current_service.source, self.current_service.destination
            ][path], band
        )

        # getting the number of slots necessary for this service across this path
        slots = self.get_number_slots(
            self.k_shortest_paths[
                self.current_service.source, self.current_service.destination
            ][path], num_bands, band, modulations
        )

        # getting the blocks
        initial_indices, values, lengths = RMSAEnv.rle(available_slots)

        # selecting the indices where the block is available, i.e., equals to one
        available_indices = np.where(values == 1)

        # selecting the indices where the block has sufficient slots
        sufficient_indices = np.where(lengths >= slots)

        # getting the intersection, i.e., indices where the slots are available in sufficient quantity
        # and using only the J first indices
        final_indices = np.intersect1d(available_indices, sufficient_indices)[: self.j]

        return initial_indices[final_indices], lengths[final_indices]


    def get_number_slots(self, path: Path, num_bands, band, modulations) -> int:
        """
        Method that computes the number of spectrum slots necessary to accommodate the service request into the path.
        The method already adds the guardband.
        """
        max_reach = max(modulation['max_reach'] for modulation in modulations)
        if path.length > max_reach:
            return -1  # Path length exceeds max reach of all modulation formats
        modulation = self.get_modulation_format(path, num_bands, band, modulations)
        #print("Modulation", modulation)
        service_bit_rate = self.current_service.bit_rate
        number_of_slots = math.ceil(service_bit_rate / modulation['capacity']) + 1
        return number_of_slots
    
    def calculate_MF(self, modulations, length):
        for i in range(len(modulations) - 1):
            if length > modulations[i + 1]['max_reach']:
                if length <= modulations[i]['max_reach']:
                    return modulations[i]
        return modulations[len(modulations) - 1]
    
    def get_modulation_format(self, path: Path, num_bands, band, modulations):
        length= path.length
        if num_bands == 1: # C band
            modulation_format = self.calculate_MF(modulations, length)
        elif num_bands == 2: # C + L band
            if band == 0: # C band
                modulation_format = self.calculate_MF(modulations, length)
            elif band == 1: # L band
                modulation_format = self.calculate_MF(modulations, length)

        return modulation_format 

    

def shortest_available_path_first_fit(env: RMSAEnv) -> Tuple[int, int, int]:
    """
    First-fit spectrum allocation on shortest available path.
    Tries all paths, all bands, and all slots systematically.
    
    Returns:
        tuple: (path_index, band_index, initial_slot_index)
               where initial_slot_index is RELATIVE to the band (0-based within band)
    """
    # Iterate over all candidate paths between source and destination
    for idp, path in enumerate(
        env.k_shortest_paths[env.current_service.source, env.current_service.destination]
    ):
        # Check path length constraint
        if path.length > 4000:  # Skip paths exceeding maximum distance
            continue
        
        # For each path, try all available bands
        for band in range(env.num_bands):
            # Get band-specific parameters
            band_config = env.BAND_CONFIG[band]
            band_num_slots = band_config['num_slots']  # C-band: 100, L-band: 156
            
            # Compute the number of slots required on this path for this band
            num_slots = env.get_number_slots(path, env.num_bands, band, env.modulations)
            
            if num_slots < 0:
                # Path length exceeds the reach of all modulation formats for this band
                continue
            
            if num_slots > band_num_slots:
                # Service requires more slots than available in this band
                continue
            
            # Iterate over possible starting slots WITHIN THIS BAND (relative indexing)
            for initial_slot in range(0, band_num_slots - num_slots + 1):
                # Check if the spectrum block is free along the entire path for this band
                # initial_slot is relative to the band start (0-based within band)
                if env.is_path_free(path, initial_slot, num_slots, band):
                    return (idp, band, initial_slot)
    
    # If no valid allocation is found, return rejection action
    return (env.k_paths, env.num_bands, env.num_spectrum_resources)



def shortest_available_path_first_fit_exhaustive(env: RMSAEnv) -> Tuple[int, int, int]:
    """
    Try ALL path-band-slot combinations until finding one that works with OSNR.
    """
    # Store all potentially valid allocations
    candidates = []
    
    for idp, path in enumerate(
        env.k_shortest_paths[env.current_service.source, env.current_service.destination]
    ):
        if path.length > 4000:
            continue
        
        for band in range(env.num_bands):
            band_config = env.BAND_CONFIG[band]
            band_num_slots = band_config['num_slots']
            
            num_slots = env.get_number_slots(path, env.num_bands, band, env.modulations)
            
            if num_slots < 0 or num_slots > band_num_slots:
                continue
            
            for initial_slot in range(0, band_num_slots - num_slots + 1):
                if env.is_path_free(path, initial_slot, num_slots, band):
                    # Found a spectrum-available allocation
                    candidates.append((idp, band, initial_slot, path, num_slots))
                    break  # First-fit: take first available slot in this path-band
    
    # Now check OSNR for each candidate
    for idp, band, initial_slot, path, num_slots in candidates:
        # Create temp service
        temp_service = copy.deepcopy(env.current_service)
        
        slot_offset, slot_end = env.get_shift(band)
        initial_slot_absolute = initial_slot + slot_offset
        
        temp_service.bandwidth = num_slots * env.channel_width
        temp_service.band = band
        temp_service.initial_slot = initial_slot_absolute
        temp_service.number_slots = num_slots
        temp_service.path = path
        temp_service.center_frequency = env._calculate_center_frequency(temp_service)
        
        modulation = env.get_modulation_format(path, env.num_bands, band, env.modulations)['modulation']
        temp_service.modulation_format = modulation
        
        # Check OSNR
        osnr_db = env.osnr_calculator.calculate_osnr(temp_service, env.topology)
        
        if osnr_db >= env.OSNR_th[modulation]:
            if env._check_existing_services_osnr(path, band, temp_service):
                # This one works!
                return (idp, band, initial_slot)
    
    # No valid allocation found
    return (env.k_paths, env.num_bands, env.num_spectrum_resources)


def shortest_available_path_first_fit_debug(env: RMSAEnv) -> Tuple[int, int, int]:
    """
    Debug version to understand why ALL allocations are failing.
    """
    service_id = env.current_service.service_id
    
    # Only print details for first few services
    verbose = (service_id < 5)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"SERVICE {service_id} DEBUG")
        print(f"{'='*80}")
        print(f"Source: {env.current_service.source} → Dest: {env.current_service.destination}")
        print(f"Bit rate: {env.current_service.bit_rate:.2f} Gbps")
        print(f"Running services in network: {len(env.topology.graph['running_services'])}")
    
    total_attempts = 0
    spectrum_ok_count = 0
    osnr_fail_count = 0
    existing_osnr_fail_count = 0
    
    for idp, path in enumerate(
        env.k_shortest_paths[env.current_service.source, env.current_service.destination]
    ):
        if path.length > 4000:
            if verbose:
                print(f"\nPath {idp}: SKIP (length={path.length:.0f} km > 4000 km)")
            continue
        
        for band in range(env.num_bands):
            band_config = env.BAND_CONFIG[band]
            band_num_slots = band_config['num_slots']
            band_name = band_config['name']
            
            num_slots = env.get_number_slots(path, env.num_bands, band, env.modulations)
            
            if num_slots < 0:
                if verbose:
                    print(f"\nPath {idp}, {band_name}: SKIP (no valid modulation)")
                continue
            
            if num_slots > band_num_slots:
                if verbose:
                    print(f"\nPath {idp}, {band_name}: SKIP (needs {num_slots} > {band_num_slots} slots)")
                continue
            
            # Check first-fit slot
            for initial_slot in range(0, band_num_slots - num_slots + 1):
                if env.is_path_free(path, initial_slot, num_slots, band):
                    spectrum_ok_count += 1
                    total_attempts += 1
                    
                    # Create temp service
                    temp_service = copy.deepcopy(env.current_service)
                    
                    slot_offset, slot_end = env.get_shift(band)
                    initial_slot_absolute = initial_slot + slot_offset
                    
                    temp_service.bandwidth = num_slots * env.channel_width
                    temp_service.band = band
                    temp_service.initial_slot = initial_slot_absolute
                    temp_service.number_slots = num_slots
                    temp_service.path = path
                    
                    center_freq = env._calculate_center_frequency(temp_service)
                    temp_service.center_frequency = center_freq
                    
                    modulation = env.get_modulation_format(path, env.num_bands, band, env.modulations)['modulation']
                    temp_service.modulation_format = modulation
                    
                    # Calculate OSNR
                    osnr_db = env.osnr_calculator.calculate_osnr(temp_service, env.topology)
                    osnr_threshold = env.OSNR_th[modulation]
                    
                    if verbose:
                        print(f"\nAttempt {total_attempts}: Path {idp}, {band_name}, Slot {initial_slot}")
                        print(f"  Path length: {path.length:.0f} km")
                        print(f"  Slots needed: {num_slots}")
                        print(f"  Modulation: {modulation}")
                        print(f"  Center freq: {center_freq/1e12:.6f} THz")
                        print(f"  OSNR calculated: {osnr_db:.3f} dB")
                        print(f"  OSNR threshold: {osnr_threshold:.3f} dB")
                    
                    if osnr_db >= osnr_threshold:
                        # Check if affects existing services
                        if env._check_existing_services_osnr(path, band, temp_service):
                            if verbose:
                                print(f"  ✓✓✓ ACCEPT ✓✓✓")
                            return (idp, band, initial_slot)
                        else:
                            existing_osnr_fail_count += 1
                            if verbose:
                                print(f"  ❌ Would degrade existing services' OSNR")
                    else:
                        osnr_fail_count += 1
                        if verbose:
                            print(f"  ❌ OSNR too low (deficit: {osnr_threshold - osnr_db:.3f} dB)")
                    
                    break  # First-fit
    
    if verbose or service_id < 10:
        print(f"\nService {service_id} REJECTED:")
        print(f"  Total attempts: {total_attempts}")
        print(f"  Spectrum OK: {spectrum_ok_count}")
        print(f"  OSNR too low: {osnr_fail_count}")
        print(f"  Affects existing: {existing_osnr_fail_count}")
        print(f"{'='*80}\n")
    
    return (env.k_paths, env.num_bands, env.num_spectrum_resources)