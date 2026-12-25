function pc_normalized = normalize_point_cloud(pc)
    % Get the centroid of the point cloud
    centroid = mean(pc, 1);
    
    % Optional: Translate the point cloud so that the centroid is at the origin (0, 0, 0)
    % pc = pc - centroid; % This step was commented out in the original Python code, so it's also commented out here
    
    % Calculate the distance from each point to the origin (Euclidean norm of each point)
    t = sqrt(sum(pc .^ 2, 2));
    
    % Get the maximum distance (the longest distance)
    m = max(t);
    
    % Normalize the point cloud to the range (-1, 1) based on the scale, actually normalizing to [-m/m, m/m] = [-1, 1]
    pc_normalized = pc / m;
    
    % Note: centroid and m are not returned as outputs, but they are used internally in the function
    % If you need to use them outside the function, you can add them to multiple return values
end