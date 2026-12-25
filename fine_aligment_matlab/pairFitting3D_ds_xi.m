function [parameter, registered_model] = pairFitting3D_ds_xi(M, S, weight, scale, nIteration, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST)
    % Initialize angles
    ang1 = [0];  % Rotation angle around x-axis
    ang2 = [0];  % Rotation angle around y-axis
    ang3 = [0];  % Rotation angle around z-axis

    [a, b, c] = ndgrid(ang1, ang2, ang3);
    N_init = numel(a);
    tmp_model = cell(1, N_init);  % Store registered models

    % Use original point cloud
    S_resampled = S;

    % Registration
    for i = 1:N_init
        % Initial parameters [rotation angles, translation vector, sigma increment]
        params0 = [a(i), b(i), c(i), 0, 0, 0, 0.5];  % [rotation angles, translation vector, sigma increment]

        % Define objective function
        objective = @(params) -log_likelihood_func(params, M.points, S_resampled.points, eye(3));

        % Define constraints
        A = [];
        b = [];
        Aeq = [];
        beq = [];
        lb = [-pi, -pi, -pi, -0.5, -0.5, -0.5, 0];  % Lower bounds
        ub = [pi, pi, pi, 0.5, 0.5, 0.5, 0.1];        % Upper bounds

        % Optimization options
        options = optimoptions('fmincon', 'Display','off', 'Algorithm', 'interior-point');

        % Call fmincon optimization
        [params_opt, ~] = fmincon(objective, params0, A, b, Aeq, beq, lb, ub, [], options);

        % Extract optimized parameters
        param{i} = params_opt;
        rotation_angles = params_opt(1:3);
        translation = params_opt(4:6);

        % Calculate rotation and translation matrix
        R = eul2rotm(rotation_angles);
        T = [R, translation'; 0, 0, 0, 1];

        % Transform point cloud
        M_points_transformed = transform_pointset(M.points, R,translation);

        % Store registered model
        tmp_model{1, i} = M_points_transformed;
    end

    % Return first result
    parameter = param{1, 1};
    registered_model = tmp_model{1, 1};
end

function log_likelihood = log_likelihood_func(params, chi, v, sigma)
    % Unpack parameters
    rotation_angles = params(1:3);  % Rotation angles
    translation = params(4:6);     % Translation vector
    sigma_increment = params(7);   % Sigma increment

    % Ensure rotation_angles is a 1x3 matrix
    rotation_angles = reshape(rotation_angles, 1, 3);

    % Update sigma
    sigma_new = sigma + sigma_increment * eye(3);

    % Calculate rotation and translation matrix
    R = eul2rotm(rotation_angles);  % Euler angles to rotation matrix
    T = [R, translation'; 0, 0, 0, 1];  % Rigid transformation matrix

    % Initialize log-likelihood
    log_likelihood = 0;
    chi_transformed = chi*R' + translation;

    % Iterate through each point in the point cloud
    for k = 1:size(chi, 1)
        % Transform point
%         chi_transformed = T * [chi(k, :)'; 1];
%         chi_transformed = chi_transformed(1:3);
%         chi_transformed = chi*R' + translation;

        % Calculate Gaussian distribution probability
        diff = chi_transformed(k, :) - v(k, :);
        exponent = -0.5 * diff * inv(sigma_new) * diff';
        det_sigma = det(sigma_new);
        prob = (2 * pi)^(-3/2) * det_sigma^(-1/2) * exp(exponent);

        % Accumulate log-likelihood
        log_likelihood = log_likelihood + log(prob);
    end
    log_likelihood = log_likelihood/k;
end

function points_transformed = transform_pointset(points, R,translation)
    % Transform point cloud
    points_transformed =points*R' + translation;
end