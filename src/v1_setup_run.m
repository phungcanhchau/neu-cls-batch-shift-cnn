% =========================================================================
% V1_SETUP_RUN: PREPARE ONE TRAINING RUN FOR DEEP NETWORK DESIGNER (-v1)
% (Prepares ONE run for the Deep Network Designer -v1 version)
%
% Run plan — change METHOD and SPLIT below for each run:
%   R1: METHOD = "C0", SPLIT = "contiguous"   baseline on new batch
%   R2: METHOD = "C1", SPLIT = "contiguous"   per-image standardization
%   R3: METHOD = "C9", SPLIT = "contiguous"   CLAHE + standardization (FINAL)
%   R4: METHOD = "C0", SPLIT = "random"       baseline, optimistic split
%   R5: METHOD = "C9", SPLIT = "random"       (optional)
%
% Steps (run section by section with Ctrl+Enter):
%   Section 1-2 : read + preprocess data, split train / val / test
%   Section 3   : open Deep Network Designer (-v1) with the 22-layer CNN
%   In the app  : Data -> Import Image Classification Data
%                   Training : imdsTrain, reflection X + Y
%                   Validation: ImageDatastore in workspace -> imdsVal
%                 Training -> Training Options (same as report Table 3) -> Train
%                 Export -> Export Trained Network and Results
%   Then run    : v1_evaluate.m
% Files needed in the same folder: readRaw.m, readStandardized.m, readCLAHE.m
% MATLAB R2024b, Deep Learning Toolbox, Image Processing Toolbox
% =========================================================================

%% ===== SECTION 1: RUN CONFIGURATION + READ + PREPROCESS DATA =====
% ---- edit these 2 lines for each run ----
METHOD = "C9";            % "C0" baseline | "C1" per-image standardization | "C9" CLAHE + standardization
SPLIT  = "contiguous";    % "contiguous" (new batch: 1-200 / 201-250 / 251-300) | "random"
% ------------------------------------------
clc; close all;
clear trainedNetwork_* trainInfoStruct_*   % remove networks exported in previous runs
% ---- repository paths (relative to the repo root) ----
root     = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, "src"));
dataDir  = fullfile(root, "data");                    % NEU-CLS class folders
modelDir = fullfile(root, "results", "models");
predDir  = fullfile(root, "results", "predictions");
tableDir = fullfile(root, "results", "tables");
figDir   = fullfile(root, "results", "figures");
cellfun(@(x) isfolder(x) || mkdir(x), {modelDir, predDir, tableDir, figDir});
classFolders = {'Crazing','Inclusion','Patches','Pitted','Rolled','Scratches'};
switch METHOD
    case "C0", readFcn = @readRaw;        inputNorm = 'zerocenter';   % network subtracts the mean image
    case "C1", readFcn = @readStandardized;   inputNorm = 'none';         % already standardized per image
    case "C9", readFcn = @readCLAHE; inputNorm = 'none';
    otherwise, error('METHOD must be "C0", "C1" or "C9".');
end
imds = imageDatastore(fullfile(dataDir, classFolders), ...
    'LabelSource', 'foldernames', 'ReadFcn', readFcn);
fprintf('Total images: %d\n', numel(imds.Files));

%% ===== SECTION 2: SPLIT TRAIN / VALIDATION / TEST =====
[~, names] = cellfun(@fileparts, imds.Files, 'UniformOutput', false);
idx = str2double(regexp(names, '\d+$', 'match', 'once'));   % index at the end of file name
assert(~any(isnan(idx)), 'Could not read the index from some file names.');

part = strings(numel(idx), 1);
switch SPLIT
    case "contiguous"
        part(idx <= 200) = "train";
        part(idx > 200 & idx <= 250) = "val";
        part(idx > 250) = "test";
    case "random"
        rng(0);                                   % same random split as the scripted experiments
        cats = categories(imds.Labels);
        for k = 1:numel(cats)
            ii = find(imds.Labels == cats{k});
            ii = ii(randperm(numel(ii)));
            part(ii(1:200))   = "train";
            part(ii(201:250)) = "val";
            part(ii(251:end)) = "test";
        end
    otherwise
        error('SPLIT must be "contiguous" or "random".');
end
imdsTrain = subset(imds, find(part == "train"));
imdsVal   = subset(imds, find(part == "val"));
imdsTest  = subset(imds, find(part == "test"));

cTr = countEachLabel(imdsTrain); cVa = countEachLabel(imdsVal); cTe = countEachLabel(imdsTest);
disp(table(cTr.Label, cTr.Count, cVa.Count, cTe.Count, ...
    'VariableNames', {'Class', 'Train', 'Validation', 'Test'}));   % must be 200 / 50 / 50
fprintf('\nRUN: %s | %s split | input layer Normalization = %s\n', METHOD, SPLIT, inputNorm);

%% ===== SECTION 3: OPEN DEEP NETWORK DESIGNER (-v1) =====
% The 22-layer CNN of the report (4 x [conv3x3-BN-ReLU-maxpool] + GAP + dropout + FC).
% (The first time you can build it by drag-and-drop; later runs use this prebuilt network for speed.)
layers = buildLayers(inputNorm);
deepNetworkDesigner(layers, "-v1");

% =========================================================================
function layers = buildLayers(inputNorm)
    layers = [
        imageInputLayer([200 200 1], 'Normalization', inputNorm, 'Name', 'input')
        convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
        convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv2')
        batchNormalizationLayer('Name', 'bn2')
        reluLayer('Name', 'relu2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv3')
        batchNormalizationLayer('Name', 'bn3')
        reluLayer('Name', 'relu3')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool3')
        convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv4')
        batchNormalizationLayer('Name', 'bn4')
        reluLayer('Name', 'relu4')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool4')
        globalAveragePooling2dLayer('Name', 'gap')
        dropoutLayer(0.4, 'Name', 'drop')
        fullyConnectedLayer(6, 'Name', 'fc')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'output')];
end
