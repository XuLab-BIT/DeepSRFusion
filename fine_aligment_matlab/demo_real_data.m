% Clear workspace and command window
clear all;
clc;

% Set experiment name and save path
experimentName = 'storm_nup96_dgmr_dgmr';
savePath = fullfile(pwd, 'ExperimentResults/dgmr_real'); % You can modify this to your desired save path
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

% Load data directly from Python output .mat file
filename = 'real_data_result_dgmr.mat';
dataFilePath = fullfile('D:', 'user', 'work',  'DeepSRFusion','DeepSRFusion', 'checkpoints', 'test', filename);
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
pixel_size = 1;
% CPU/GPU settings (CPU = 0, GPU = 1)
USE_GPU_GAUSSTRANSFORM = 1;
USE_GPU_EXPDIST = 0;

p_time = 24;% Python program runtime, manually added
dists = [0.07,0.05,0.02];
% dists = [0.07,0.05,0.02,0.05,0.07];
iter = 5; 
USE_SYMMETRY = 0;   % flag for imposing symmetry prio knowledge

scale = 0.1;
t_main = tic;

%%
for term = 1:terms    

 % Load data from Python results
    dgmr = particles(term,:);
    for i= 1:size(dgmr,2)
        subParticles{1,i}.points = double(dgmr{1,i}.points/pixel_size) ;
        % Ensure sigma and sigmaz are column vectors, then concatenate horizontally
        sigma_xy = double(dgmr{1,i}.sigma(:))/pixel_size;  % Convert to column vector
        sigma_z = double(dgmr{1,i}.sigmaz(:))/pixel_size;  % Convert to column vector
        subParticles{1,i}.sigma = [sigma_xy, sigma_z];  % Horizontally concatenate into N×2 matrix
        subParticles{1,i}.gt_model = [1,1,1];
    end

    tic;
    
%     [scale,scales_vec,cost_log,idxP] = scale_sweep(subParticles,50,1);
%     scales = [];
%     for dist = 1:size(dists,2)
% %         [scale,scales_vec,cost_log,idxP] = scale_sweep(subParticles,50,1);
%         [superParticle_realign,dgmr_realign_all_iter,~] = one2all3D_fused(subParticles, iter,scale, '.', subParticles, USE_SYMMETRY, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST,dists(dist));
%         subParticles = dgmr_realign_all_iter{iter};
% %         scales = [scales,scale];
%     end
%     [superParticle_realign,dgmr_realign_all_iter,~] = one2all3D_fused(subParticles, iter,scale, '.', subParticles, USE_SYMMETRY, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST,dists);
    [superParticle_realign,dgmr_realign_all_iter] = one2all3D_xi(subParticles, iter,scale, '.', subParticles, USE_SYMMETRY, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST);
    time=toc(t_main);    
    visualizeCloud3D(superParticle_realign{1,iter+1}*pixel_size,0.05, 0,1);
    visualizeSMLM3D(superParticle_realign{1,iter+1}*100,0.05, 1);
    visualizeCloud3D(superParticle_realign{1,1}*pixel_size,0.05, 0,1);   
    %% Transform back
    scale = 0.1;
    Model = load('../data/Visualize_reference/nup96.mat').particles{1,1};
    superParticle_realign{1,6} = superParticle_realign{1,6}-mean(superParticle_realign{1,6});
    [RM,finalParticles] = pairFitting3D_xi(superParticle_realign{1,6},Model.coords(:,1:3)/129,  ...
                               scale, USE_GPU_GAUSSTRANSFORM, USE_GPU_EXPDIST);
    finalParticles = (finalParticles-mean(finalParticles))*pixel_size;
    idxZ  = find(finalParticles(:,3) > 100 | finalParticles(:,3) < -100 ...
              | finalParticles(:,2) > 100 | finalParticles(:,2) < -100 ...
              |finalParticles(:,1) >100|finalParticles(:,1) < -100);
    finalParticles(idxZ,:) = [];
%     finalParticles = superParticle_realign{1,6}*RM';
    finalParticles = finalParticles*129;
    visualizeCloud3D(finalParticles,5, 0,100);
%     visualizeSMLM3D(finalParticles,0.05, 1);
%     visualizeCloud3D(superParticle_realign{1,6}*100,5, 0,100);

%     nClust = 2;
%     superParticle_cluster = separateClusters_realdata(dgmr_realign_all_iter{1,5},superParticle_realign{1,6},RM, 0, nClust);
%     superParticle_final = [superParticle_cluster{1,1};-superParticle_cluster{1,2}];
%     visualizeCloud3D(superParticle_final*100,5, 0);


%     visualizeSMLM3D(Model.coords(:,1:3),0.05, 1);
% visualizeSMLM3D(superParticle_realign{1,6}*RM'*100,0.05, 1);

end
%%

result.particle_number = particle_number;
result.terms = terms;
result.realign_iter = realign_iter;
% cluster_realign_iter = 3; % 不考虑聚类
result.pixel_size = pixel_size;
result.finalParticles = finalParticles;
result.superParticle_realign = superParticle_realign;
result.dgmr_realign_all_iter = dgmr_realign_all_iter;
result.time = time;
finalSaveFilename = fullfile(savePath, [experimentName, '.mat']);
save(finalSaveFilename, 'result');

% ptc = finalParticles;
ptc = superParticle_realign{1,6}*129;

% ptc = result.finalParticles;
% experimentName = 'storm_nup96_dgmr_notrans_500';

idxZ_top = find(ptc(:,3)>0);
top = ptc(idxZ_top,:);
idxZ_bottom = find(ptc(:,3)<0);
bottom = ptc(idxZ_bottom,:);

% superparticles = [];
% for i = 1: size(particles,2)
%     superparticles = [superparticles;particles{1,i}.points];
% end
% visualizeCloud3D(double(superparticles*100),5, 0);
