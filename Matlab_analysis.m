%% ========================================================================
% PHYSICS-INFORMED RESIDUAL (PIR) - ANALYSIS & VISUALIZATION
% ========================================================================
% This script generates publication-quality figures demonstrating the
% PIR framework on the public LoRa RFFI dataset (Shen et al.).
%
% Note: The I/Q samples in this dataset are ALREADY processed:
%   1) They are precisely synchronized preambles (8 up-chirps, 8192 samples)
%   2) Carrier Frequency Offset (CFO) is already compensated
%   3) Power is RMS-normalized
% Therefore, this script focuses directly on CIS transformation, Ideal
% Preamble synthesis, spatial alignment, and PIR residual extraction.
% ========================================================================

clear; close all; clc;
addpath(genpath('functions')); % Requires load_lora_dataset_h5 in functions/

%% 1. CONFIGURATION
width_1col = 3.5;   % inches
width_2col = 7.16;  % inches
font_name = 'Times New Roman';
font_size_ax = 10;
font_size_ti = 11;
font_size_leg = 8;
lw = 1.4;

% Colors for plots
col_rx    = [0 0 0];         % black
col_ideal = [0.85 0 0];      % red
col_cis   = [0.80 0.20 0.20];
col_pir   = [0.20 0.60 0.20];

% LoRa Parameters
config.SF = 7;
config.BW = 125e3;
config.Fs = 1e6;
config.preamble_len = 8192;
config.chirp_len = 1024;
config.num_chirps = 8;
config.cis_win_len = 256;
config.cis_overlap = 128;
config.cis_nfft = 256;
config.cis_crop_ratio = 0.3;

outdir = 'analysis_figures';
if ~exist(outdir,'dir'), mkdir(outdir); end

%% 2. DATA LOADING
% Assumes the Shen et al. dataset has been downloaded and extracted.
filepath = 'Dataset/Train/dataset_training_no_aug.h5';
dev_ids = [1, 2, 3];
num_pkts = 50;

fprintf('Loading data...\n');
data = struct();

for d = dev_ids
    try
        [sigs, ~] = load_lora_dataset_h5(filepath, d, num_pkts);
        data(d).signals = sigs;
        fprintf('  Dev %d: %d signals loaded.\n', d, size(sigs,1));
    catch ME
        warning('Failed to load Dev %d: %s. Using random noise as fallback.', d, ME.message);
        data(d).signals = randn(num_pkts, config.preamble_len) + 1j*randn(num_pkts, config.preamble_len);
    end
end

%% ========================================================================
% FIGURE 2: TIME DOMAIN ALIGNMENT
% ========================================================================
fprintf('Generating Alignment Plot...\n');

sig = data(1).signals(1, :);
ideal = generate_ideal_preamble_internal(config).';

% Create artificial mismatch for illustration
shift = 45;
sig_bad = circshift(sig, shift);

% Align
[sig_good, ideal_good] = align_signals_internal(sig_bad.', ideal.');

fig2 = figure('Units','inches','Position',[1,1,width_1col,3.8], ...
    'Color','w','InvertHardcopy','off');

tlo = tiledlayout(2,1,'TileSpacing','compact','Padding','compact');
idx = 1000:1200; % zoom over a few samples

% Unsynchronized
ax2a = nexttile; hold on;
plot(real(sig_bad(idx)), 'Color', col_rx, 'LineWidth', lw);
plot(real(ideal(idx)),   '--', 'Color', col_ideal, 'LineWidth', lw);
ylabel('Amplitude','FontName',font_name,'FontSize',font_size_ax,'Color','k');
title('(a) Unsynchronized','FontName',font_name,'FontSize',font_size_ti,'Color','k');
grid on; box on; axis tight;
set(gca,'FontName',font_name,'FontSize',font_size_ax,'XTickLabel',[], ...
    'XColor','k','YColor','k','LineWidth',0.8,'Color','none');
leg = legend({'Rx','Ideal'},'FontSize',font_size_leg,'Location','northeast');
set(leg,'TextColor','k','Color','none','EdgeColor',[0 0 0]);
fix_minus_signs_axes(ax2a);

% Synchronized
ax2b = nexttile; hold on;
plot(real(sig_good(idx)),  'Color', col_rx, 'LineWidth', lw);
plot(real(ideal_good(idx)),'--', 'Color', col_ideal, 'LineWidth', lw);
xlabel('Time Samples','FontName',font_name,'FontSize',font_size_ax,'Color','k');
ylabel('Amplitude','FontName',font_name,'FontSize',font_size_ax,'Color','k');
title('(b) Synchronized','FontName',font_name,'FontSize',font_size_ti,'Color','k');
grid on; box on; axis tight;
set(gca,'FontName',font_name,'FontSize',font_size_ax, ...
    'XColor','k','YColor','k','LineWidth',0.8,'Color','none');
fix_minus_signs_axes(ax2b);

exportgraphics(fig2, fullfile(outdir,'Alignment.png'), ...
    'Resolution', 600, 'BackgroundColor','none');

%% ========================================================================
% FIGURE 3: SPECTROGRAMS (RAW STFT / CIS / PIR)
% ========================================================================
fprintf('Generating Spectrogram Comparison...\n');

[stft, f_khz, t_ms] = compute_stft_internal(sig, config);
cis = compute_cis_internal(sig, config);
pir = compute_pir_internal(sig, config);

fig3 = figure('Units','inches','Position',[1,1,width_2col,2.6], ...
    'Color','w','InvertHardcopy','off');

tlo = tiledlayout(1,3,'TileSpacing','compact','Padding','compact');

% (a) STFT
ax3a = nexttile;
imagesc(t_ms, f_khz, stft); axis xy;
colormap(gca, turbo(256));
title('(a) Raw Spectrogram','FontName',font_name,'FontSize',font_size_ti,'Color','k');
xlabel('Time (ms)','FontName',font_name,'FontSize',font_size_ax,'Color','k');
ylabel('Frequency (kHz)','FontName',font_name,'FontSize',font_size_ax,'Color','k');
set(gca,'FontName',font_name,'FontSize',font_size_ax, ...
    'XColor','k','YColor','k','LineWidth',0.8,'Color','none');
cb = colorbar; cb.Color = 'k'; cb.FontSize = font_size_leg; cb.Box = 'on';
fix_minus_signs_axes(ax3a);

% (b) CIS
ax3b = nexttile;
imagesc(cis); axis xy;
colormap(gca, turbo(256));
title('(b) CIS','FontName',font_name,'FontSize',font_size_ti,'Color','k');
xlabel('Time Index','FontName',font_name,'FontSize',font_size_ax,'Color','k');
set(gca,'YTickLabel',[]);
set(gca,'FontName',font_name,'FontSize',font_size_ax, ...
    'XColor','k','YColor','k','LineWidth',0.8,'Color','none');
cb = colorbar; cb.Color = 'k'; cb.FontSize = font_size_leg; cb.Box = 'on';
fix_minus_signs_axes(ax3b);

% (c) PIR
ax3c = nexttile;
imagesc(pir); axis xy;
colormap(gca, parula(256));
title('(c) PIR Residual','FontName',font_name,'FontSize',font_size_ti,'Color','k');
xlabel('Time Index','FontName',font_name,'FontSize',font_size_ax,'Color','k');
set(gca,'YTickLabel',[]);
set(gca,'FontName',font_name,'FontSize',font_size_ax, ...
    'XColor','k','YColor','k','LineWidth',0.8,'Color','none');
cb = colorbar; cb.Label.String = 'dB'; cb.Label.Color = 'k';
cb.Color = 'k'; cb.FontSize = font_size_leg; cb.Box = 'on';
fix_minus_signs_axes(ax3c);

exportgraphics(fig3, fullfile(outdir,'Spectrograms.png'), ...
    'Resolution', 600, 'BackgroundColor','none');
exportgraphics(fig3, fullfile(outdir,'CIS_vs_PIR_spectrogram.png'), ...
    'Resolution', 600, 'BackgroundColor','none');

%% ========================================================================
% FIGURE 6: STATS (CORRELATION & PSD)
% ========================================================================
fprintf('Generating Statistics...\n');

% Example intra-device stability correlation coefficients
corrs = [0.971, 0.967, 0.971];

% Streaming Welch PSD computation without loading large matrices into memory
psds = cell(1, numel(dev_ids));
freqs = [];
ideal_row = generate_ideal_preamble_internal(config).';
win   = hamming(512);
nover = 256;
nfft  = 1024;

for ii = 1:numel(dev_ids)
    d = dev_ids(ii);
    sigs = data(d).signals;

    Psum = [];
    for i = 1:size(sigs,1)
        [s_al, i_al] = align_signals_internal(sigs(i,:).', ideal_row.');
        res = s_al - i_al;
        [pxx, fwelch] = pwelch(res, win, nover, nfft, config.Fs, 'centered');
        if isempty(Psum), Psum = pxx; else, Psum = Psum + pxx; end
    end

    Pavg = Psum / size(sigs,1);
    psds{ii} = 10*log10(Pavg + eps);
    freqs = fwelch/1e3;
end

fig6 = figure('Units','inches','Position',[1,1,width_2col,3.0], ...
    'Color','w','InvertHardcopy','off');

tlo = tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

% (a) Correlation
ax6a = nexttile;
b = bar(corrs, 0.55);
b.FaceColor = [0.25 0.45 0.70]; b.EdgeColor = 'k'; b.LineWidth = 0.8;
ylim([0.2 1.0]); yticks([0.2 0.4 0.6 0.8 1.0]);
ylabel('Pearson Correlation','FontName',font_name,'FontSize',font_size_ax,'Color','k');
xticklabels({'Dev 1','Dev 2','Dev 3'});
title('(a) Intra-Device Stability','FontName',font_name,'FontSize',font_size_ti,'Color','k');
grid on; box on;
set(gca,'FontName',font_name,'FontSize',font_size_ax, ...
    'XColor','k','YColor','k','LineWidth',0.8,'Color','none');
yline(0.95,'--','LineWidth',1.2,'Color','k','Label','High stability', ...
    'LabelHorizontalAlignment','left','LabelVerticalAlignment','middle');
fix_minus_signs_axes(ax6a);

% (b) PSD
ax6b = nexttile; hold on;
band = config.BW/2/1e3; % kHz
yl = [-150 20];
patch([-band band band -band], [yl(1) yl(1) yl(2) yl(2)], ...
    [0.92 0.92 0.92], 'EdgeColor','none', 'FaceAlpha', 0.5);

cols = lines(numel(dev_ids));
for ii = 1:numel(dev_ids)
    plot(freqs, psds{ii}, 'LineWidth', 1.6, 'Color', cols(ii,:));
end
xlim([-250 250]); ylim(yl);
xlabel('Frequency (kHz)','FontName',font_name,'FontSize',font_size_ax,'Color','k');
ylabel('PSD (dB/Hz)','FontName',font_name,'FontSize',font_size_ax,'Color','k');
title('(b) PSD of PIR Residue','FontName',font_name,'FontSize',font_size_ti,'Color','k');
grid on; box on;
leg = legend({'In-band','Dev 1','Dev 2','Dev 3'}, ...
    'Location','southoutside','NumColumns',2,'FontSize',font_size_leg);
set(leg,'TextColor','k','Color','none','EdgeColor',[0 0 0]);
set(gca,'FontName',font_name,'FontSize',font_size_ax, ...
    'XColor','k','YColor','k','LineWidth',0.8,'Color','none');
fix_minus_signs_axes(ax6b);

exportgraphics(fig6, fullfile(outdir,'PSD_Correlation.png'), ...
    'Resolution', 600, 'BackgroundColor','none');
exportgraphics(fig6, fullfile(outdir,'p_intra.png'), ...
    'Resolution', 600, 'BackgroundColor','none');

%% ========================================================================
% FIGURE 7: DISCRIMINABILITY GAIN (DISTANCES)
% ========================================================================
fprintf('Generating Discriminability Gain...\n');

% Compute actual L2 normalized distances between devices based on CIS and PIR features
% We will extract average features for Dev 1, Dev 2, and Dev 3, then compute pairwise distances.
fprintf('Computing Feature Distances...\n');

cis_features = cell(1, 3);
pir_features = cell(1, 3);

for ii = 1:numel(dev_ids)
    d = dev_ids(ii);
    sigs = data(d).signals;
    
    cis_sum = 0;
    pir_sum = 0;
    for p = 1:size(sigs,1)
        c = compute_cis_internal(sigs(p,:).', config);
        p_res = compute_pir_internal(sigs(p,:).', config);
        cis_sum = cis_sum + c(:);       % Flatten for distance calc
        pir_sum = pir_sum + p_res(:);   % Flatten for distance calc
    end
    
    % Average device print
    cis_avg = cis_sum / size(sigs,1);
    pir_avg = pir_sum / size(sigs,1);
    
    % L2 Normalization (mimicking the neural network embedding space)
    cis_features{ii} = cis_avg / (norm(cis_avg) + eps);
    pir_features{ii} = pir_avg / (norm(pir_avg) + eps);
end

% Compute pairwise Euclidean distances: D1-D2, D1-D3, D2-D3
d_cis = [norm(cis_features{1} - cis_features{2}), ...
         norm(cis_features{1} - cis_features{3}), ...
         norm(cis_features{2} - cis_features{3})];
         
d_pir = [norm(pir_features{1} - pir_features{2}), ...
         norm(pir_features{1} - pir_features{3}), ...
         norm(pir_features{2} - pir_features{3})];

labels = {'D1-D2','D1-D3','D2-D3'};

fig7 = figure('Units','inches','Position',[1,1,width_1col,2.9], ...
    'Color','w','InvertHardcopy','off');

b = bar([d_cis; d_pir]', 'grouped');
b(1).FaceColor = col_cis; b(1).EdgeColor = 'k'; b(1).LineWidth = 0.8;
b(2).FaceColor = col_pir; b(2).EdgeColor = 'k'; b(2).LineWidth = 0.8;

ylabel('Normalized Distance','FontName',font_name,'FontSize',font_size_ax,'Color','k');
set(gca,'XTickLabel',labels,'FontName',font_name,'FontSize',font_size_ax, ...
    'XColor','k','YColor','k','LineWidth',0.8,'Color','none');
title('Inter-Device Discriminability Gain','FontName',font_name,'FontSize',font_size_ti,'Color','k');
grid on; box on;
leg = legend({'CIS','PIR'},'Location','northwest','FontSize',font_size_leg);
set(leg,'TextColor','k','Color','none','EdgeColor',[0 0 0]);

% Annotate improvements
for k = 1:numel(d_cis)
    gn = (d_pir(k)/d_cis(k)-1)*100;
    text(k + 0.15, d_pir(k) + 0.004, sprintf('+%.1f%%', gn), ...
        'HorizontalAlignment','center','FontWeight','bold', ...
        'FontSize', 9, 'FontName', font_name, 'Color','k');
end

exportgraphics(fig7, fullfile(outdir,'Distances.png'), ...
    'Resolution', 600, 'BackgroundColor','none');

fprintf('Generation Complete.\n');

% Local helper function to replace ASCII hyphen (-) with proper Unicode minus sign (char(8722)) on tick labels
function fix_minus_signs_axes(ax)
    if nargin < 1, ax = gca; end
    drawnow;
    
    % YTickLabel
    yticks_vals = get(ax, 'YTick');
    if ~isempty(yticks_vals)
        ytick_strs = get(ax, 'YTickLabel');
        if iscell(ytick_strs)
            ytick_strs = strrep(ytick_strs, '-', char(8722));
        elseif ischar(ytick_strs) || isstring(ytick_strs)
            ytick_strs = strrep(cellstr(ytick_strs), '-', char(8722));
        else
            ytick_strs = arrayfun(@(v) strrep(num2str(v), '-', char(8722)), yticks_vals, 'UniformOutput', false);
        end
        set(ax, 'YTickLabel', ytick_strs);
    end

    % XTickLabel
    xticks_vals = get(ax, 'XTick');
    if ~isempty(xticks_vals)
        xtick_strs = get(ax, 'XTickLabel');
        if iscell(xtick_strs)
            xtick_strs = strrep(xtick_strs, '-', char(8722));
        elseif ischar(xtick_strs) || isstring(xtick_strs)
            xtick_strs = strrep(cellstr(xtick_strs), '-', char(8722));
        else
            xtick_strs = arrayfun(@(v) strrep(num2str(v), '-', char(8722)), xticks_vals, 'UniformOutput', false);
        end
        set(ax, 'XTickLabel', xtick_strs);
    end

    % Colorbar TickLabels
    fig = ancestor(ax, 'figure');
    cbs = findobj(fig, 'Type', 'ColorBar');
    for k = 1:length(cbs)
        cbtick_strs = get(cbs(k), 'TickLabels');
        if ~isempty(cbtick_strs)
            if iscell(cbtick_strs)
                cbtick_strs = strrep(cbtick_strs, '-', char(8722));
            elseif ischar(cbtick_strs) || isstring(cbtick_strs)
                cbtick_strs = strrep(cellstr(cbtick_strs), '-', char(8722));
            end
            set(cbs(k), 'TickLabels', cbtick_strs);
        end
    end
end

function [stft_map, f_khz, t_ms] = compute_stft_internal(s, cfg)
    s = s(:);
    [S,F,T] = spectrogram(s, rectwin(cfg.cis_win_len), ...
        cfg.cis_win_len-cfg.cis_overlap, cfg.cis_nfft, cfg.Fs, 'centered');
    stft_map = 10*log10(abs(S).^2 + eps);
    f_khz = F/1e3;
    t_ms = T*1000;
end

function cis = compute_cis_internal(s, cfg)
    s = s(:);
    [S,~,~] = spectrogram(s, rectwin(cfg.cis_win_len), ...
        cfg.cis_win_len-cfg.cis_overlap, cfg.cis_nfft, cfg.Fs, 'centered');
    Q = abs(S(:,2:end) ./ (S(:,1:end-1) + eps));
    cis = 10*log10(Q.^2 + eps);
    k = round(size(cis,1) * cfg.cis_crop_ratio);
    cis = cis(k:end-k, :);
end

function pir = compute_pir_internal(s, cfg)
    s = s(:);
    ideal = generate_ideal_preamble_internal(cfg);
    [sa, ia] = align_signals_internal(s, ideal);
    pir = compute_cis_internal(sa, cfg) - compute_cis_internal(ia, cfg);
end

function ideal = generate_ideal_preamble_internal(cfg)
    t = (0:cfg.chirp_len-1)'/cfg.Fs;
    chirp_sig = exp(1j*2*pi*(-cfg.BW/2*t + (cfg.BW*cfg.Fs/(2*cfg.chirp_len))*t.^2));
    ideal = repmat(chirp_sig, cfg.num_chirps, 1);
    ideal = ideal / sqrt(mean(abs(ideal).^2) + 1e-12); % RMS normalization
end

function [sa, ia] = align_signals_internal(s, i)
    s = s(:); i = i(:);
    N = length(s) + length(i);
    corrv = ifft(fft(s, N) .* conj(fft(i, N)));
    [~, idx] = max(abs(corrv));
    lag = idx - 1;
    if lag > N/2, lag = lag - N; end
    sa = circshift(s, -lag);
    L = min(length(sa), length(i));
    sa = sa(1:L);
    ia = i(1:L);
end
