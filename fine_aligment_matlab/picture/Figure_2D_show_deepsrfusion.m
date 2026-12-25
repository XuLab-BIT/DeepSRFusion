function [ ] = Figure_2D_show_deepsrfusion(particles1, particles2, name, Recon_color_highb_smooth, Recon_color_highb, output_folder)
%% 参数设置
sz = 256;  % 图像大小
zm = 1;    % 放大倍数 1nm对应的像素？
gp_factor = zm*2;

if nargin < 4
    Recon_color_highb_smooth = 0.15; % 0.15,0.4
    Recon_color_highb = 0.1;% 线性拉伸高亮度值
end

% 保存提取的数据和处理后的图像
if ~exist(output_folder, 'dir')
    mkdir(output_folder);  % 如果目录不存在，则创建
end

%% 处理两组点云 - 分开处理但显示在同一张图上
% 创建函数内辅助函数处理单组点云
    function [srim, smoothim, colorim_smooth, colorim] = process_particles(particles, anglez, plane, gp_factor, Recon_color_highb_smooth, Recon_color_highb)
        % 旋转点云
        rz = [cos(anglez) -sin(anglez) 0 ; sin(anglez) cos(anglez),0 ;0 0 1];
        particles_trans = particles*rz;
        reconx = particles_trans(:,1)+sz/2;  % 提取x坐标
        recony = particles_trans(:,2)+sz/2;  % 提取y坐标
        reconz = particles_trans(:,3)+sz/2;  % 提取y坐标
        
        % 根据平面类型重构图像
        if strcmp(plane, 'xy')
            srim = SRreconstructhist(sz, zm, reconx, recony, 0);
        elseif strcmp(plane, 'xz')
            srim = SRreconstructhist(sz, zm, reconz, reconx, 0);
        elseif strcmp(plane, 'yz')
            srim = SRreconstructhist(sz, zm, reconz, recony, 0);
        else
            srim = SRreconstructhist(sz, zm, reconx, recony, 0);
        end
        
        srim = double(srim);  % 转换为双精度类型
        
        % 高斯平滑
        smoothim = imgaussfilt(srim, [gp_factor, gp_factor]);  
        imstr_smooth = imstretch_linear(smoothim, 0, Recon_color_highb_smooth, 0, 255);
        colorim_smooth = uint8(imstr_smooth);
        
        % 不经过高斯平滑
        imstr = imstretch_linear(imgaussfilt(srim, [1, 1]), 0, Recon_color_highb, 0, 255);
        colorim = uint8(imstr);
    end

%% 显示与成像 xy 平面
anglez = 0;
% 处理第一组点云
[srim1, smoothim1, colorim_smooth1, colorim1] = process_particles(particles1, anglez, 'xy', gp_factor, Recon_color_highb_smooth, Recon_color_highb);
% 处理第二组点云
[srim2, smoothim2, colorim_smooth2, colorim2] = process_particles(particles2, anglez, 'xy', gp_factor, Recon_color_highb_smooth, Recon_color_highb);

% 合并图像 - 使用最大值合并保持亮度
combined_smooth = max(colorim_smooth1, colorim_smooth2);
combined_raw = max(colorim1, colorim2);

% 保存合并后的图像
imwrite(combined_smooth, hot(256), fullfile(output_folder, ['xy_gauss_', name]));
imwrite(combined_raw, hot(256), fullfile(output_folder, ['xy_', name]));

%% 显示与成像 zx 平面
anglez = -pi/8;
% 处理第一组点云
[srim1, smoothim1, colorim_smooth1, colorim1] = process_particles(particles1, anglez, 'xz', gp_factor, Recon_color_highb_smooth, Recon_color_highb);
% 处理第二组点云
[srim2, smoothim2, colorim_smooth2, colorim2] = process_particles(particles2, anglez, 'xz', gp_factor, Recon_color_highb_smooth, Recon_color_highb);

% 合并图像
combined_smooth = max(colorim_smooth1, colorim_smooth2);
combined_raw = max(colorim1, colorim2);

% 保存合并后的图像
imwrite(combined_smooth, hot(256), fullfile(output_folder, ['xz_gauss_', name]));
imwrite(combined_raw, hot(256), fullfile(output_folder, ['xz_', name]));

%% 显示与成像 zy 平面
anglez = 0;
% 处理第一组点云
[srim1, smoothim1, colorim_smooth1, colorim1] = process_particles(particles1, anglez, 'yz', gp_factor*1.5, Recon_color_highb_smooth/1.5, Recon_color_highb);
% 处理第二组点云
[srim2, smoothim2, colorim_smooth2, colorim2] = process_particles(particles2, anglez, 'yz', gp_factor*1.5, Recon_color_highb_smooth/1.5, Recon_color_highb);

% Gamma 调整 (仅对平滑版本)
colorim_smooth1 = imadjust(colorim_smooth1, [], [], 1.9);
colorim_smooth2 = imadjust(colorim_smooth2, [], [], 1.9);

% 合并图像
combined_smooth = max(colorim_smooth1, colorim_smooth2);
combined_raw = max(colorim1, colorim2);

% 保存合并后的图像
imwrite(combined_smooth, hot(256), fullfile(output_folder, ['yz_gauss_', name]));
imwrite(combined_raw, hot(256), fullfile(output_folder, ['yz_', name]));

%% 显示与成像 斜上角 
anglex = -pi/8;
angley = pi/4;
rx = [1 0 0 ; 0 cos(anglex) -sin(anglex); 0 sin(anglex) cos(anglex)];
ry = [cos(angley) 0 sin(angley); 0 1 0 ; -sin(angley) 0 cos(angley)];

% 处理第一组点云
particles1_trans = particles1 * rx * ry;
[srim1, smoothim1, colorim_smooth1, colorim1] = process_particles(particles1_trans, anglez, 'xy', gp_factor, Recon_color_highb_smooth, Recon_color_highb);

% 处理第二组点云
particles2_trans = particles2 * rx * ry;
[srim2, smoothim2, colorim_smooth2, colorim2] = process_particles(particles2_trans, anglez, 'xy', gp_factor, Recon_color_highb_smooth, Recon_color_highb);

% 合并图像
combined_smooth = max(colorim_smooth1, colorim_smooth2);
combined_raw = max(colorim1, colorim2);

% 保存合并后的图像
imwrite(combined_smooth, hot(256), fullfile(output_folder, ['xy45_gauss_', name]));
imwrite(combined_raw, hot(256), fullfile(output_folder, ['xy45_', name]));
end