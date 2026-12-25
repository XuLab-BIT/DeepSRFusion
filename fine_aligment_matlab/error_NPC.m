function avg_distance = error_NPC(all_particles)
    n = size(all_particles,2); % Get the number of particles, all_gt_sites is a cell array, each element is an Nx3 matrix
    total_distance = 0;
    total_sites = 0;
    for i = 1:n
%         src = normalize_point_cloud(all_gt_sites{i}); % Get source point cloud
        src = all_particles{i}.gt_model;
        for j = i+1:n
%             tgt = normalize_point_cloud(all_gt_sites{j}); % Get target point cloud
            tgt =all_particles{j}.gt_model;
            
            % Calculate the minimum distance between two point clouds
            % Use pdist2 to calculate the pairwise distances between two point sets
%             [~, min_indices] = pdist2(src, tgt); % Get indices of nearest neighbors (not needed here, as we use Python-like direct distance computation)
            distances = pdist2(src, tgt); % Get distance matrix (NxM matrix, directly obtaining distances)
            
            % For each point in the source point cloud, get the minimum distance to the target, and calculate the mean value
            min_distances_per_src = min(distances, [], 2); % Take minimum value for each row
%             min_distances_per_src = min_distances_per_src(all_particles{i}.site_labeled,:);
            avg_min_distance = mean(min_distances_per_src); % Calculate mean value
            
            % Accumulate average minimum distances
            total_distance = total_distance + avg_min_distance;
        end
    end
    
    % Calculate the average distance between all pairs
    avg_distance = total_distance / (n * (n - 1) / 2);
%     avg_distance = total_distance / n;
end