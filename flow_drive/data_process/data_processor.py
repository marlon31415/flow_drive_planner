import numpy as np
from tqdm import tqdm

from nuplan.common.actor_state.state_representation import Point2D

from flow_drive.data_process.roadblock_utils import route_roadblock_correction
from flow_drive.data_process.agent_process import (
    agent_past_process,
    sampled_tracked_objects_to_array_list,
    sampled_static_objects_to_array_list,
    agent_future_process,
)
from flow_drive.data_process.map_process import get_neighbor_vector_set_map, map_process
from flow_drive.data_process.ego_process import (
    get_ego_past_array_from_scenario,
    get_ego_future_array_from_scenario,
    get_ego_past_array_from_history_buffer,
    calculate_additional_ego_states,
)
from flow_drive.data_process.utils import convert_to_model_inputs
from flow_drive.data_process.utils import convert_absolute_quantities_to_relative
from flow_drive.data_process.utils import route_to_local_frame

import multiprocessing
from multiprocessing import Process, Queue
import queue
import time


class DataProcessor(object):
    def __init__(self, config):

        self._save_dir = getattr(config, "save_path", None)

        self.past_time_horizon = config.past_time_horizon  # [seconds]
        self.num_past_poses = 10 * self.past_time_horizon
        self.future_time_horizon = config.future_time_horizon  # [seconds]
        self.num_future_poses = 10 * self.future_time_horizon

        self.num_agents = config.agent_num
        self.num_static = config.static_objects_num
        self.max_ped_bike = (
            10  # Limit the number of pedestrians and bicycles in the agent.
        )
        self._radius = 100  # [m] query radius scope relative to the current pose.

        self._map_features = [
            "LANE",
            "LEFT_BOUNDARY",
            "RIGHT_BOUNDARY",
        ]  # name of map features to be extracted.
        self._max_elements = {
            "LANE": config.lane_num,
            "LEFT_BOUNDARY": config.lane_num,
            "RIGHT_BOUNDARY": config.lane_num,
        }  # maximum number of elements to extract per feature layer.
        self._max_points = {
            "LANE": config.lane_len,
            "LEFT_BOUNDARY": config.lane_len,
            "RIGHT_BOUNDARY": config.lane_len,
        }  # maximum number of points per feature to extract per feature layer.

        # Corrected on-route roadblock ids, cached on the first inference step.
        # route_roadblock_correction is ego-pose dependent (starting-block selection, off-route
        # graft, loop removal), so re-running it every simulation step makes the on-route lanes
        # (route_lane_ids) flip near intersections even when the input route is fixed/overridden.
        # A DataProcessor is created per scenario in the planner's initialize(), so caching here is
        # scoped to a single scenario: correct once at the initial ego pose, then reuse.
        self._route_roadblock_ids_corrected = None

    # Use for inference
    def observation_adapter(
        self,
        history_buffer,
        traffic_light_data,
        map_api,
        route_roadblock_ids,
        route_maneuver_positions,
        route_maneuver_headings=None,
        device="cpu",
        route_polyline=None,
        route_polyline_valid=None,
    ):
        """
        ego
        """
        ego_state = history_buffer.current_state[0]
        ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
        anchor_ego_state = np.array(
            [ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading],
            dtype=np.float64,
        )
        ego_agent_past, time_stamps_past = get_ego_past_array_from_history_buffer(
            history_buffer, self.num_past_poses
        )

        """
        neighbor
        """
        observation_buffer = (
            history_buffer.observation_buffer
        )  # Past observations including the current
        neighbor_agents_past, neighbor_agents_types = (
            sampled_tracked_objects_to_array_list(observation_buffer)
        )
        static_objects, static_objects_types = sampled_static_objects_to_array_list(
            observation_buffer[-1]
        )
        ego_agent_past, neighbor_agents_past, _, static_objects = agent_past_process(
            ego_agent_past,
            neighbor_agents_past,
            neighbor_agents_types,
            self.num_agents,
            static_objects,
            static_objects_types,
            self.num_static,
            self.max_ped_bike,
            anchor_ego_state,
        )

        """
        Map
        """
        # Simply fixing disconnected routes without pre-searching for reference lines.
        # Correct once (at the initial ego pose) and cache: re-correcting every step makes the
        # on-route lanes flip near intersections. See _route_roadblock_ids_corrected in __init__.
        if self._route_roadblock_ids_corrected is None:
            self._route_roadblock_ids_corrected = route_roadblock_correction(
                ego_state, map_api, route_roadblock_ids
            )
        route_roadblock_ids = self._route_roadblock_ids_corrected
        coords, traffic_light_data, speed_limit, lane_route = (
            get_neighbor_vector_set_map(
                map_api,
                self._map_features,
                ego_coords,
                self._radius,
                traffic_light_data,
            )
        )
        vector_map = map_process(
            route_roadblock_ids,
            anchor_ego_state,
            coords,
            traffic_light_data,
            speed_limit,
            lane_route,
            self._map_features,
            self._max_elements,
            self._max_points,
        )

        ego_current_state = calculate_additional_ego_states(
            ego_agent_past, time_stamps_past
        )

        """
        Route
        """
        route_batch = {
            "route_maneuver_positions": np.array([route_maneuver_positions]),
            "anchor_ego_state": anchor_ego_state[np.newaxis, :],
        }
        if route_maneuver_headings is not None:
            route_batch["route_maneuver_headings"] = np.array(
                [route_maneuver_headings], dtype=np.float32
            )
        if route_polyline is not None:
            route_batch["route_polyline"] = np.array([route_polyline], dtype=np.float64)
            route_batch["route_polyline_valid"] = np.array(
                [route_polyline_valid], dtype=bool
            )
        route_batch_local = route_to_local_frame(
            route_batch
        )  # Function is designed to process batches
        route_maneuver_positions = route_batch_local[
            "route_maneuver_positions"
        ].squeeze(
            0
        )  # convert_to_model_inputs unsqueezes again
        if route_maneuver_headings is not None:
            route_maneuver_headings = route_batch_local[
                "route_maneuver_headings"
            ].squeeze(0)
        # Explicit validity masks: a real point can sit at [0, 0] after the transform.
        route_maneuver_valid = route_batch_local["route_maneuver_valid"].squeeze(0)

        # print("ego current state:", ego_current_state)

        data = {
            "neighbor_agents_past": neighbor_agents_past[:, -21:],
            "ego_current_state": ego_current_state,  # ego centric x, y, cos, sin, vx, vy, ax, ay, steering angle, yaw rate, we only use x, y, cos, sin during inference
            "static_objects": static_objects,
            "route_maneuver_positions": route_maneuver_positions,
        }
        if route_maneuver_headings is not None:
            data["route_maneuver_headings"] = route_maneuver_headings
        data["route_maneuver_valid"] = route_maneuver_valid.numpy().astype(np.bool_)
        if route_polyline is not None:
            data["route_polyline"] = route_batch_local["route_polyline"].squeeze(0)
            data["route_polyline_valid"] = (
                route_batch_local["route_polyline_valid"].squeeze(0).numpy().astype(np.bool_)
            )
        data.update(vector_map)
        data = convert_to_model_inputs(data, device)

        return data

    def process_scenario(self, scenario):
        map_name = scenario._map_name
        token = scenario.token
        map_api = scenario.map_api
        scenario_type = scenario.scenario_type

        """
        ego & agents past
        """
        ego_state = scenario.initial_ego_state
        ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
        anchor_ego_state = np.array(
            [ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading],
            dtype=np.float64,
        )
        ego_agent_past, time_stamps_past = get_ego_past_array_from_scenario(
            scenario, self.num_past_poses, self.past_time_horizon
        )  # list[EgoState]

        present_tracked_objects = scenario.initial_tracked_objects.tracked_objects
        past_tracked_objects = [
            tracked_objects.tracked_objects
            for tracked_objects in scenario.get_past_tracked_objects(
                iteration=0,
                time_horizon=self.past_time_horizon,
                num_samples=self.num_past_poses,
            )
        ]
        sampled_past_observations = past_tracked_objects + [present_tracked_objects]
        neighbor_agents_past, neighbor_agents_types = (
            sampled_tracked_objects_to_array_list(sampled_past_observations)
        )

        static_objects, static_objects_types = sampled_static_objects_to_array_list(
            present_tracked_objects
        )

        ego_agent_past, neighbor_agents_past, neighbor_indices, static_objects = (
            agent_past_process(
                ego_agent_past,
                neighbor_agents_past,
                neighbor_agents_types,
                self.num_agents,
                static_objects,
                static_objects_types,
                self.num_static,
                self.max_ped_bike,
                anchor_ego_state,
            )
        )

        """
        Map
        """
        route_roadblock_ids = scenario.get_route_roadblock_ids()
        traffic_light_data = list(scenario.get_traffic_light_status_at_iteration(0))

        if route_roadblock_ids != [""]:
            route_roadblock_ids = route_roadblock_correction(
                ego_state, map_api, route_roadblock_ids
            )

        coords, traffic_light_data, speed_limit, lane_route = (
            get_neighbor_vector_set_map(
                map_api,
                self._map_features,
                ego_coords,
                self._radius,
                traffic_light_data,
            )
        )

        vector_map = map_process(
            route_roadblock_ids,
            anchor_ego_state,
            coords,
            traffic_light_data,
            speed_limit,
            lane_route,
            self._map_features,
            self._max_elements,
            self._max_points,
        )

        """
        ego & agents future
        """
        ego_agent_future = get_ego_future_array_from_scenario(
            scenario, ego_state, self.num_future_poses, self.future_time_horizon
        )

        present_tracked_objects = scenario.initial_tracked_objects.tracked_objects
        future_tracked_objects = [
            tracked_objects.tracked_objects
            for tracked_objects in scenario.get_future_tracked_objects(
                iteration=0,
                time_horizon=self.future_time_horizon,
                num_samples=self.num_future_poses,
            )
        ]

        sampled_future_observations = [present_tracked_objects] + future_tracked_objects
        future_tracked_objects_array_list, _ = sampled_tracked_objects_to_array_list(
            sampled_future_observations
        )
        neighbor_agents_future = agent_future_process(
            anchor_ego_state,
            future_tracked_objects_array_list,
            self.num_agents,
            neighbor_indices,
        )

        """
        ego current
        """
        ego_current_state = calculate_additional_ego_states(
            ego_agent_past, time_stamps_past
        )

        # gather data
        data = {
            "map_name": map_name,
            "token": token,
            "scenario_type": scenario_type,
            "anchor_ego_state": anchor_ego_state,
            "ego_current_state": ego_current_state,
            "ego_agent_future": ego_agent_future,
            "neighbor_agents_past": neighbor_agents_past,
            "neighbor_agents_future": neighbor_agents_future,
            "static_objects": static_objects,
        }
        data.update(vector_map)

        self.save_to_disk(self._save_dir, data)

    def exclude_existing_scenarios(self, scenarios, saved_npz_files):
        """
        Exclude scenarios that have already been processed and saved to disk.
        :param scenarios: List of scenario objects to process.
        :param saved_npz_files: List of already saved npz files.
        :return: Filtered list of scenarios.
        """
        existing_scenarios = set()
        for file in saved_npz_files:
            map_name, token = file.split("_")[:2]
            # remove the .npz extension
            token = token.split(".")[0]
            existing_scenarios.add((map_name, token))

        filtered_scenarios = [
            scen
            for scen in scenarios
            if (scen._map_name, scen.token) not in existing_scenarios
        ]
        return filtered_scenarios

    # Use for data preprocess
    def work(self, scenarios):
        for scenario in tqdm(scenarios):
            self.process_scenario(scenario)

    def save_to_disk(self, dir, data):
        np.savez(f"{dir}/{data['map_name']}_{data['token']}.npz", **data)

    def work_multiprocess(self, scenarios, n_processes):
        """
        Parallelize processing of a list of scenarios using multiprocessing.
        Each worker processes a subset of scenarios and has its own progress bar.
        :param scenarios: List of scenario objects to process.
        :param n_processes: Number of worker processes to launch.
        """
        # on some platforms you must set the start method before creating any queues or processes
        multiprocessing.set_start_method("spawn", force=True)

        scenarios_per_process = np.array_split(scenarios, n_processes)

        processes = []
        for i in range(n_processes):
            p = Process(
                target=self._worker,
                args=(
                    list(scenarios_per_process[i]),
                    i,
                ),  # Pass scenario chunk and process_id
                name=f"worker_{i}",
            )
            p.daemon = (
                True  # Daemonize processes so they exit when the main program exits
            )
            p.start()
            processes.append(p)

        # Wait for all workers (allow Ctrl-C)
        try:
            for p in processes:
                p.join()
        except KeyboardInterrupt:
            print("Terminating all processes...")
            for p in processes:
                p.terminate()  # Forcefully terminate
                p.join()  # Wait for termination to complete
        finally:
            # A small delay to ensure tqdm progress bars from child processes have finished printing
            time.sleep(1.0)
            print("All processes finished.")

    def _worker(self, scenarios_chunk, process_id: int):
        """
        Worker loop: processes its assigned chunk of scenarios with its own progress bar.
        :param scenarios_chunk: List of scenario objects for this worker to process.
        :param process_id: The ID of this process, used for positioning the progress bar.
        """
        # Ensure tqdm is imported within the worker if not globally available in the spawned process context
        # from tqdm import tqdm
        # import multiprocessing # Already imported at the top level

        process_name = multiprocessing.current_process().name
        for scenario in tqdm(
            scenarios_chunk, desc=f"{process_name}", position=process_id, leave=True
        ):
            try:
                self.process_scenario(scenario)
            except Exception as e:
                # you may want to log this to a file instead
                # Using print here might interleave output with tqdm, consider logging
                print(
                    f"[{process_name}] Error on {scenario.token if hasattr(scenario, 'token') else 'unknown scenario'}: {e}"
                )
