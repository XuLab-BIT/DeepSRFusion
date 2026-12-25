% Author: Tailong Chen, Beijing Institute of Technology, Beijing, China

function [ ] = Figure_2D_show(particles,name,Recon_color_highb_smooth,Recon_color_highb,output_folder)
%% 参数设置
% if nargin < 3
%     Recon_color_highb_smooth = 0.15; % 0.15,0.4
%     Recon_color_highb = 0.1;% 线性拉伸高亮度值
% end
sz = 256;  % 图像大小
zm = 1;    % 放大倍数 1nm对应的像素？
% pixcel_size= 10;

gp_factor = zm*2;
% gp_factor = zm*2.5;

if nargin < 3
    Recon_color_highb_smooth = 0.15; % 0.15,0.4
    Recon_color_highb = 0.1;% 线性拉伸高亮度值
end


% Recon_color_highb_smooth =Recon_color_highb_smooth/zm; % 0.15,0.4
% Recon_color_highb =Recon_color_highb/zm;% 线性拉伸高亮度值

% 保存提取的数据和处理后的图像
% output_folder = 'D:\xijiayi\毕业相关\小论文\图\素材\result';  % 指定保存路径
if ~exist(output_folder, 'dir')
    mkdir(output_folder);  % 如果目录不存在，则创建
end
%% 从点中提取坐标
reconx = particles(:,1)+sz/2;  % 提取x坐标
recony = particles(:,2)+sz/2;  % 提取y坐标
reconz = particles(:,3)+sz/2;  % 提取y坐标

%% 显示与成像 xy 平面
anglez = -pi/8;
% anglez = 0;
rz = [cos(anglez) -sin(anglez) 0 ; sin(anglez) cos(anglez),0 ;0 0 1];
particles_trans = particles*rz;
reconx = particles_trans(:,1)+sz/2;  % 提取x坐标
recony = particles_trans(:,2)+sz/2;  % 提取y坐标
reconz = particles_trans(:,3)+sz/2;  % 提取y坐标

srim = SRreconstructhist(sz, zm, reconx, recony, 0);  % 重构图像
srim = double(srim);  % 转换为双精度类型
% 高斯平滑
smoothim = imgaussfilt(srim, [gp_factor,gp_factor]);  
imstr_smooth = imstretch_linear(smoothim, 0, Recon_color_highb_smooth, 0, 255);  % 线性拉伸
colorim_smooth = uint8(imstr_smooth);  % 转换为8位图像
% 
% % Gamma < 1：变亮（适用于暗图）
colorim_smooth = imadjust(colorim_smooth, [], [],1.5);
% % % Gamma > 1：变暗（适用于亮图）
% % enhanced_img = imadjust(gray_img, [], [], 1.5);

% 示例计算值（颜色映射依据）
[~,C,~] = kmeans_error(particles);

% 将颜色值映射到网格（类似强度处理）
color_val_img = zeros(sz);
for i = 1:length(x)
    xi = round(x(i));
    yi = round(y(i));
    if xi >= 1 && xi <= img_size(2) && yi >= 1 && yi <= img_size(1)
        color_val_img(yi, xi) = C(i); % 直接赋值（或取平均）
    end
end

% 应用色图（如 jet）
cmap = jet(256);               % 选择色图
color_idx = round(rescale(color_val_img, 1, 256)); % 归一化到色图索引
color_img = ind2rgb(color_idx, cmap); % 转换为 RGB 图像

imwrite(colorim_smooth,hot(256), fullfile(output_folder,['xy_gauss_' ,name]));
% 不经过高斯平滑
imstr = imstretch_linear(imgaussfilt(srim, [1, 1]), 0, Recon_color_highb, 0, 255);  % 线性拉伸
colorim = uint8(imstr);  % 转换为8位图像
% figure; imshow(colorim, hot(256));  % 显示图像
% axis tight
% hold on;
imwrite(colorim,hot(256), fullfile(output_folder,['xy_' ,name]));

%% 显示与成像 zx 平面 高斯模糊
anglez = -pi/8;
% anglez = 0;
rz = [cos(anglez) -sin(anglez) 0 ; sin(anglez) cos(anglez),0 ;0 0 1];
particles_trans = particles*rz;
reconx = particles_trans(:,1)+sz/2;  % 提取x坐标
recony = particles_trans(:,2)+sz/2;  % 提取y坐标
reconz = particles_trans(:,3)+sz/2;  % 提取y坐标
srim = SRreconstructhist(sz, zm, reconz,reconx,  0);  % 重构图像
srim = double(srim);  % 转换为双精度类型
% 高斯平滑
smoothim = imgaussfilt(srim, [gp_factor, gp_factor]);  
% smoothim = histeq(smoothim); % 直方图均衡化
imstr_smooth = imstretch_linear(smoothim, 0, Recon_color_highb_smooth, 0, 255);  % 线性拉伸
colorim_smooth = uint8(imstr_smooth);  % 转换为8位图像
% figure; imshow(colorim_smooth, hot(256));  % 显示图像
% axis tight
% hold on;
imwrite(colorim_smooth,hot(256), fullfile(output_folder,['xz_gauss_' ,name]));
% 不经过高斯平滑
imstr = imstretch_linear(imgaussfilt(srim, [1, 1]), 0, Recon_color_highb, 0, 255);  % 线性拉伸% 线性拉伸
colorim = uint8(imstr);  % 转换为8位图像
% figure; imshow(colorim, hot(256));  % 显示图像
% axis tight
% hold on;
imwrite(colorim,hot(256), fullfile(output_folder,['xz_' ,name]));
%% 显示与成像 zy 平面 高斯模糊
% Recon_color_highb_smooth = 2;
anglez = 0;
% anglez = -pi/8;
rz = [cos(anglez) -sin(anglez) 0 ; sin(anglez) cos(anglez),0 ;0 0 1];
particles_trans = particles*rz;
reconx = particles_trans(:,1)+sz/2;  % 提取x坐标
recony = particles_trans(:,2)+sz/2;  % 提取y坐标
reconz = particles_trans(:,3)+sz/2;  % 提取y坐标
srim = SRreconstructhist(sz, zm, reconz,recony,  0);  % 重构图像
srim = double(srim);  % 转换为双精度类型
% 高斯平滑
smoothim = imgaussfilt(srim, [gp_factor, gp_factor]);  
% smoothim = histeq(smoothim); % 直方图均衡化
imstr_smooth = imstretch_linear(smoothim, 0, Recon_color_highb_smooth, 0, 255);  % 线性拉伸
colorim_smooth = uint8(imstr_smooth);  % 转换为8位图像

% % % Gamma < 1：变亮（适用于暗图）
% colorim_smooth = imadjust(colorim_smooth, [], [],1.5);
% % % % Gamma > 1：变暗（适用于亮图）
% % % enhanced_img = imadjust(gray_img, [], [], 1.5);

% figure; imshow(colorim_smooth, hot(256));  % 显示图像
% axis tight
% hold on;
imwrite(colorim_smooth,hot(256), fullfile(output_folder,['yz_gauss_' ,name]));
% 不经过高斯平滑
imstr = imstretch_linear(imgaussfilt(srim, [1, 1]), 0, Recon_color_highb, 0, 255);  % 线性拉伸% 线性拉伸
colorim = uint8(imstr);  % 转换为8位图像
% figure; imshow(colorim, hot(256));  % 显示图像
% axis tight
% hold on;
imwrite(colorim,hot(256), fullfile(output_folder,['yz_' ,name]));
%% 显示与成像 斜上角 
anglex = -pi/8;
angley = pi/4;
rx = [1 0 0 ; 0 cos(anglex) -sin(anglex); 0 sin(anglex) cos(anglex)];
ry = [cos(angley) 0 sin(angley); 0 1 0 ; -sin(angley) 0 cos(angley)];
particles_trans = particles_trans*ry;
reconx = particles_trans(:,1)+sz/2;  % 提取x坐标
recony = particles_trans(:,2)+sz/2;  % 提取y坐标
reconz = particles_trans(:,3)+sz/2;  % 提取y坐标
srim = SRreconstructhist(sz, zm, reconx, recony, 0);  % 重构图像
srim = double(srim);  % 转换为双精度类型
% 高斯平滑
smoothim = imgaussfilt(srim, [gp_factor, gp_factor]);  
% smoothim = histeq(smoothim); % 直方图均衡化
imstr_smooth = imstretch_linear(smoothim, 0, Recon_color_highb_smooth, 0, 255);  % 线性拉伸
colorim_smooth = uint8(imstr_smooth);  % 转换为8位图像
% figure; imshow(colorim_smooth, hot(256));  % 显示图像
% axis tight
% hold on;
imwrite(colorim_smooth,hot(256), fullfile(output_folder,['xy45_gauss_' ,name]));
% 不经过高斯平滑
imstr = imstretch_linear(imgaussfilt(srim, [1, 1]), 0, Recon_color_highb, 0, 255);  % 线性拉伸% 线性拉伸
colorim = uint8(imstr);  % 转换为8位图像
% figure; imshow(colorim, hot(256));  % 显示图像
% axis tight
% hold on;
imwrite(colorim,hot(256), fullfile(output_folder,['xy45_' ,name]));
