% Clear workspace and command window
clear all;
clc;

% Set experiment name and save path
experimentName = '107_sigam4_dol50_loc5';
savePath = fullfile(pwd, 'ExperimentResults'); % You can modify this to your desired save path
if ~exist(savePath, 'dir')
    mkdir(savePath);
end

% Add required paths
% Select the code block suitable for your operating system
% for linux
% path_mex_matlab1 = genpath('build/mex/');
% path_mex_matlab2 = genpath('build/figtree/src/mex/');
% path_matlab = genpath('MATLAB');

% for windows
path_mex_matlab1 = genpath('gausstransform');
path_mex_matlab2 = genpath('expdist');
path_matlab = genpath('MATLAB');
path_picture = genpath('picture');

addpath(path_mex_matlab1);
addpath(path_mex_matlab2);
addpath(path_matlab);
addpath(path_picture);

% Load data directly from your Python output .mat file
filename = 'sim_data_result_dgmr.mat';
dataFilePath = fullfile('D:', 'xijiayi', 'work',  'DeepSRFusion','DeepSRFusion','checkpoints', 'test', filename);
if ~exist(dataFilePath, 'file')
    error('Data file does not exist: %s', dataFilePath);
end
load(dataFilePath);

% Set parameters
particle_number = size(particles,2);

terms = 1;
realign_iter = 5;
% cluster_realign_iter = 3; % Clustering not considered
data_filter_scale = 80;
data_filter_sigma = 0;
pixel_size = 100;
% CPU/GPU settings (CPU = 0, GPU = 1)
USE_GPU_GAUSSTRANSFORM = 1;
USE_GPU_EXPDIST = 0;
scale = 10 ; 
p_time = 0;% Python program runtime, manually added


t_main = tic;

% Initialize error variables
error_dgmr_sum = [];
error_realgin_sum = [];
error_cluster_sum = [];
error_final_sum = [];

kmeans_dgmr_sum = [];
kmeans_realgin_sum = [];
kmeans_cluster_sum = [];
kmeans_final_sum = [];
time_all = [];

dgmr_realign_all_iter_all = cell(1);
cluster_realign_all_iter_all = cell(1);

for term = 1:terms
    t_terms = tic;

       dgmr = particles(term,:);
    
    
    
    % Start timing
    tic;
    % Perform one2all3D alignment
    USE_SYMMETRY = 0;   % Flag for imposing symmetry prior knowledge
    [superParticle_realign, dgmr_realign_all_iter] = one2all3D_sim(dgmr, realign_iter,scale, '.', dgmr, USE_SYMMETRY, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST,pixel_size);
    visualizeCloud3D(superParticle_realign{1,6},5, 0,100);
%    visualizeCloud3D(result.superParticle_realign{6},5, 0);
%     % Separate particle clusters
%     nClust = 2; 
%     [superParticle_cluster, particles_cluster, gt_all_after_cluster] = separateClusters_gt(dgmr_realign_all_iter{1, 5}, superParticle_realign{1, 6}, 0, nClust);

%     % Calculate center and process final super particle
% %     center = mean(superParticle_realign{1, 6});    
%     superParticle_final = [superParticle_cluster{1, 1}; -superParticle_cluster{1, 2}];
%     particles_cluster_change = [particles_cluster{1, 1}, particles_cluster{1, 2}];
% 
%     % Fine alignment after clustering
%     [superParticle_realign_after_cluster, cluster_realign_all_iter, ~] = one2all3D(particles_cluster_change, cluster_realign_iter,scale, M1, '.', particles_cluster_change, USE_SYMMETRY, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST);
% 

    % Calculate errors
    dgmr_realign = dgmr_realign_all_iter{1, realign_iter};
%     cluster_realign = cluster_realign_all_iter{1, 3};

    error_dgmr = error_NPC(dgmr);
    error_realign = error_NPC(dgmr_realign);
%     error_cluster = [error_NPC(particles_cluster{1, 1}), error_NPC(particles_cluster{1, 2})];
    error_final = error_NPC(dgmr_realign);

    % Process ground truth model data
    [super_gt_final, super_gt_realign, super_gt_dgmr] = processGroundTruthData(dgmr_realign, dgmr_realign, dgmr);

%     error_subparticles = error_NPC(subParticles);

    kmeans_final = kmeans_error(super_gt_final);
%     kmeans_sub = kmeans_error(gt_subparticles);
    kmeans_dgmr = kmeans_error(super_gt_dgmr);
    kmeans_realign = kmeans_error(super_gt_realign);

    % Save error results
    error_dgmr_sum = [error_dgmr_sum; error_dgmr];
    error_realgin_sum = [error_realgin_sum; error_realign];
%     error_cluster_sum = [error_cluster_sum; error_cluster];
    error_final_sum = [error_final_sum; error_final];

    kmeans_dgmr_sum = [kmeans_dgmr_sum; kmeans_dgmr];
    kmeans_realgin_sum = [kmeans_realgin_sum; kmeans_realign];
%     kmeans_cluster_sum = [kmeans_cluster_sum; error_cluster];
    kmeans_final_sum = [kmeans_final_sum; kmeans_final];

    time = toc(t_terms);
    disp(['term ' num2str(term) ' done in ' num2str(time) ' seconds']);
    time_all = [time_all,time];
    dgmr_realign_all_iter_all(term) = {dgmr_realign_all_iter};
%     cluster_realign_all_iter_all(term)  = {cluster_realign_all_iter};

end

% End timing
time = toc(t_main);
disp(['done in ' num2str(time) ' seconds']);

% Calculate mean and standard deviation of errors
error_all.dgmr = error_dgmr_sum;
error_all.dgmr_realign = error_realgin_sum;
% error_all.cluster = error_cluster_sum;
error_all.final = error_final_sum;

dgmr_mean = mean(error_dgmr_sum);
dgmr_realgin_mean = mean(error_realgin_sum);
final_mean = mean(error_final_sum);

error_all_avarge = [dgmr_mean, dgmr_realgin_mean, final_mean];
error_all.avarge = error_all_avarge;
error_all.std = [std(error_dgmr_sum), std(error_realgin_sum), std(error_final_sum)];



Kmeans_error_all.dgmr = kmeans_dgmr_sum;
Kmeans_error_all.dgmr_realign = kmeans_realgin_sum;
% Kmeans_error_all.cluster = error_cluster_sum;
Kmeans_error_all.final = kmeans_final_sum;

Kmeans_dgmr_mean = mean(kmeans_dgmr_sum);
Kmeans_dgmr_realgin_mean = mean(kmeans_realgin_sum);
Kmeans_final_mean = mean(kmeans_final_sum);

kmeans_all_avarge = [Kmeans_dgmr_mean, Kmeans_dgmr_realgin_mean, Kmeans_final_mean];
Kmeans_error_all.avarge = kmeans_all_avarge;
Kmeans_error_all.std = [std(kmeans_dgmr_sum), std(kmeans_realgin_sum), std(kmeans_final_sum)];

% Save all relevant information to structure
result.experimentName = experimentName;
result.dataFileName = filename;
result.particle_number = particle_number;
result.terms = terms;
result.USE_GPU_GAUSSTRANSFORM = USE_GPU_GAUSSTRANSFORM;
result.USE_GPU_EXPDIST = USE_GPU_EXPDIST;
result.USE_SYMMETRY = USE_SYMMETRY;
result.realign_iter = realign_iter; % Number of iterations for first one2all3D
% result.cluster_realign_iter = cluster_realign_iter; % Number of iterations for one2all3D after clustering
% result.nClust = nClust;
result.error_all = error_all;
result.Kmeans_error_all = Kmeans_error_all;

result.dgmr_realign_all_iter = dgmr_realign_all_iter_all;
result. cluster_realign_all_iter= cluster_realign_all_iter_all;
% result. cluster_realign_all_iter= cluster_realign_all_iter_all;
result. superParticle_realign= superParticle_realign;
% result. superParticle_realign_after_cluster= superParticle_realign_after_cluster;

result.time_whole = time;
result.time = time_all;
result.time_mean = mean(time_all);
result.time_std = std(time_all);
result.scale = scale;
result.p_time = p_time;
% Save final result structure
finalSaveFilename = fullfile(savePath, [experimentName, '.mat']);
% save(finalSaveFilename, 'result');



% Helper function: Load sub-particles from simulated data
function subParticles = loadSubParticles(particles, start, stop)
    subParticles = cell(1, 200);
    i = 1;
    for j = start:stop
        if size(particles{1, j}.coords(:, 1:3), 1) > 10
            subParticles{1, i}.points = particles{1, j}.coords(:, 1:3);
            subParticles{1, i}.sigma = [particles{1, j}.coords(:, 5), particles{1, j}.coords(:, 6)];
            subParticles{1, i}.gt_model = particles{1, j}.gt_model;
            subParticles{1, i}.site_labeled = particles{1, j}.site_labeled;
            i = i + 1;
        end
    end
end

% Helper function: Remove empty cells
function subParticles = removeEmptyCells(subParticles)
    subParticles(cellfun(@isempty, subParticles)) = [];
end

% Helper function: Load dgmr results
function superParticle_dgmr = loadDgmrResult(term)
    filePath = fullfile('..', 'checkpoints', 'test', ['dgmr_result_row', num2str(term), '.txt']);
    if ~exist(filePath, 'file')
        error('dgmr result file does not exist: %s', filePath);
    end
    superParticle_dgmr = load(filePath);
end

% Helper function: Load dgmr ground truth model results
function dgmr_gt = loadDgmrGtResult(term)
    filePath = fullfile('..', 'checkpoints', 'test', ['dgmr_result_gt', num2str(term), '.txt']);
    if ~exist(filePath, 'file')
        error('dgmr ground truth model result file does not exist: %s', filePath);
    end
    dgmr_gt = load(filePath);
end

% Helper function: Process dgmr results
function dgmr = processDgmrResults(subParticles, superParticle_dgmr, dgmr_gt)
    N = numel(subParticles);
    dgmr = cell(1, N);
    numall = 1;
    for i = 1:N
        num = size(subParticles{1, i}.points, 1);
        dgmr{1, i}.points = superParticle_dgmr(numall:numall + num - 1, :);
        dgmr{1, i}.sigma = subParticles{1, i}.sigma;
        dgmr{1, i}.gt_model = dgmr_gt(16 * (i - 1) + 1:16 * (i - 1) + 16, :);
        dgmr{1, i}.site_labeled = subParticles{1, i}.site_labeled;
        numall = numall + num;
    end
end

% Helper function: Process ground truth model data
function [super_gt_final, super_gt_realign, super_gt_dgmr] = processGroundTruthData(cluster_realign, dgmr_realign, dgmr)
    super_gt_final = [];
    super_gt_realign = [];
    super_gt_dgmr = [];
    for i = 1:size(dgmr_realign, 2)
        gt_final = cluster_realign{1, i}.gt_model;
%         gt_final = gt_final(cluster_realign{1, i}.site_labeled, :);
        super_gt_final = [super_gt_final; gt_final];

        gt_realign = dgmr_realign{1, i}.gt_model;
%         gt_realign = gt_realign(dgmr_realign{1, i}.site_labeled, :);
        super_gt_realign = [super_gt_realign; gt_realign];

        gt_dgmr = dgmr{1, i}.gt_model;
%         gt_dgmr = gt_dgmr(dgmr{1, i}.site_labeled, :);
        super_gt_dgmr = [super_gt_dgmr; gt_dgmr];
    end
end