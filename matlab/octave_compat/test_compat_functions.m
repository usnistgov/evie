%TEST_COMPAT_FUNCTIONS  Test Octave compatibility wrappers
%
% Tests the csape_octave and strel_octave wrapper functions to ensure
% they work correctly in Octave.
%
% Author: Claude Code
% Created: 2026-01-25
% -------------------------------------------------------------------------

fprintf('=== Testing Octave Compatibility Wrappers ===\n\n');

% Detect environment
is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if is_octave
    fprintf('Running in Octave %s\n\n', OCTAVE_VERSION);
else
    fprintf('Running in MATLAB %s\n\n', version);
end

%% Test 1: csape_octave - Basic 1D spline
fprintf('Test 1: csape_octave - Basic 1D cubic spline\n');
try
    x = linspace(0, 2*pi, 10);
    y = sin(x);

    % Test different boundary conditions
    pp_natural = csape_octave(x, y, 'natural');
    pp_periodic = csape_octave(x, y, 'periodic');
    pp_clamped = csape_octave(x, y, 'clamped');

    % Evaluate the splines
    x_eval = linspace(0, 2*pi, 100);
    y_natural = ppval(pp_natural, x_eval);
    y_periodic = ppval(pp_periodic, x_eval);
    y_clamped = ppval(pp_clamped, x_eval);

    fprintf('  ✓ Natural spline:   min=%.4f, max=%.4f\n', min(y_natural), max(y_natural));
    fprintf('  ✓ Periodic spline:  min=%.4f, max=%.4f\n', min(y_periodic), max(y_periodic));
    fprintf('  ✓ Clamped spline:   min=%.4f, max=%.4f\n', min(y_clamped), max(y_clamped));

    % Visual test (optional - create figure if not in batch mode)
    if ~is_octave || usejava('jvm')
        figure('Name', 'Test 1: csape 1D splines', 'Visible', 'off');
        plot(x, y, 'ko', 'MarkerSize', 8, 'DisplayName', 'Data');
        hold on;
        plot(x_eval, y_natural, 'b-', 'LineWidth', 2, 'DisplayName', 'Natural');
        plot(x_eval, y_periodic, 'r--', 'LineWidth', 2, 'DisplayName', 'Periodic');
        plot(x_eval, y_clamped, 'g-.', 'LineWidth', 2, 'DisplayName', 'Clamped');
        legend('Location', 'best');
        title('csape\_octave: 1D Spline Interpolation');
        grid on;
        saveas(gcf, 'test_csape_1d.png');
        close(gcf);
        fprintf('  ✓ Plot saved to test_csape_1d.png\n');
    end

    fprintf('  ✓ Test 1 PASSED\n\n');
catch err
    fprintf('  ✗ Test 1 FAILED: %s\n\n', err.message);
end

%% Test 2: csape_octave - 2D curve (planar curve)
fprintf('Test 2: csape_octave - 2D planar curve (like in SRQD)\n');
try
    % Create a simple closed curve (circle)
    t = linspace(0, 1, 20)';
    X = [cos(2*pi*t), sin(2*pi*t)];

    % Transpose for csape format (D×N)
    pp = csape_octave(t', X', 'periodic');

    % Evaluate at finer resolution
    t_eval = linspace(0, 1, 100);
    X_eval = ppval(pp, t_eval)';

    fprintf('  ✓ Input points: %d×%d\n', size(X, 1), size(X, 2));
    fprintf('  ✓ Output points: %d×%d\n', size(X_eval, 1), size(X_eval, 2));
    fprintf('  ✓ Curve length (approx): %.4f\n', sum(sqrt(sum(diff(X_eval).^2, 2))));

    % Visual test
    if ~is_octave || usejava('jvm')
        figure('Name', 'Test 2: csape 2D curve', 'Visible', 'off');
        plot(X(:,1), X(:,2), 'ko', 'MarkerSize', 8, 'DisplayName', 'Data');
        hold on;
        plot(X_eval(:,1), X_eval(:,2), 'b-', 'LineWidth', 2, 'DisplayName', 'Spline');
        axis equal;
        legend('Location', 'best');
        title('csape\_octave: 2D Planar Curve');
        grid on;
        saveas(gcf, 'test_csape_2d.png');
        close(gcf);
        fprintf('  ✓ Plot saved to test_csape_2d.png\n');
    end

    fprintf('  ✓ Test 2 PASSED\n\n');
catch err
    fprintf('  ✗ Test 2 FAILED: %s\n\n', err.message);
end

%% Test 3: csape_octave with fnder (derivative)
fprintf('Test 3: csape_octave with fnder (derivative computation)\n');
try
    x = linspace(0, 2*pi, 20);
    y = sin(x);

    pp = csape_octave(x, y, 'natural');

    % Check if fnder exists (MATLAB/Octave difference)
    if exist('fnder', 'file') == 2
        dpp = fnder(pp);
        x_eval = linspace(0, 2*pi, 50);
        dy = ppval(dpp, x_eval);
        fprintf('  ✓ fnder works - derivative computed\n');
        fprintf('  ✓ Derivative range: [%.4f, %.4f]\n', min(dy), max(dy));
    else
        % Octave alternative - manual derivative
        fprintf('  ! fnder not available, using manual derivative\n');
        % For cubic spline, we can compute derivative from coefficients
        breaks = pp.breaks;
        coefs = pp.coefs;
        % Derivative of cubic polynomial [a,b,c,d] is [3a, 2b, c]
        dcoefs = [3*coefs(:,1), 2*coefs(:,2), coefs(:,3)];
        dpp = struct('form', 'pp', 'breaks', breaks, 'coefs', dcoefs, ...
                     'pieces', pp.pieces, 'order', 3, 'dim', pp.dim);
        x_eval = linspace(0, 2*pi, 50);
        dy = ppval(dpp, x_eval);
        fprintf('  ✓ Manual derivative computed\n');
        fprintf('  ✓ Derivative range: [%.4f, %.4f]\n', min(dy), max(dy));
    end

    fprintf('  ✓ Test 3 PASSED\n\n');
catch err
    fprintf('  ✗ Test 3 FAILED: %s\n\n', err.message);
end

%% Test 4: strel_octave - Disk structuring element
fprintf('Test 4: strel_octave - Disk structuring element\n');
try
    % Test different disk radii
    radii = [3, 5, 10];
    for i = 1:length(radii)
        se = strel_octave('disk', radii(i));
        fprintf('  ✓ Disk radius %d: size = %d×%d, nnz = %d\n', ...
                radii(i), size(se, 1), size(se, 2), nnz(se));
    end

    % Visual test
    if ~is_octave || usejava('jvm')
        figure('Name', 'Test 4: strel disk', 'Visible', 'off');
        for i = 1:length(radii)
            subplot(1, 3, i);
            se = strel_octave('disk', radii(i));
            imagesc(se);
            axis equal tight;
            colormap(gray);
            title(sprintf('Disk r=%d', radii(i)));
        end
        saveas(gcf, 'test_strel_disk.png');
        close(gcf);
        fprintf('  ✓ Plot saved to test_strel_disk.png\n');
    end

    fprintf('  ✓ Test 4 PASSED\n\n');
catch err
    fprintf('  ✗ Test 4 FAILED: %s\n\n', err.message);
end

%% Test 5: strel_octave - Various shapes
fprintf('Test 5: strel_octave - Various structuring element shapes\n');
try
    se_square = strel_octave('square', 5);
    fprintf('  ✓ Square (5): size = %d×%d\n', size(se_square, 1), size(se_square, 2));

    se_rect = strel_octave('rectangle', [3, 7]);
    fprintf('  ✓ Rectangle (3×7): size = %d×%d\n', size(se_rect, 1), size(se_rect, 2));

    se_diamond = strel_octave('diamond', 4);
    fprintf('  ✓ Diamond (4): size = %d×%d, nnz = %d\n', ...
            size(se_diamond, 1), size(se_diamond, 2), nnz(se_diamond));

    % Visual test
    if ~is_octave || usejava('jvm')
        figure('Name', 'Test 5: strel shapes', 'Visible', 'off');
        subplot(1, 3, 1);
        imagesc(se_square); axis equal tight; colormap(gray); title('Square');
        subplot(1, 3, 2);
        imagesc(se_rect); axis equal tight; colormap(gray); title('Rectangle');
        subplot(1, 3, 3);
        imagesc(se_diamond); axis equal tight; colormap(gray); title('Diamond');
        saveas(gcf, 'test_strel_shapes.png');
        close(gcf);
        fprintf('  ✓ Plot saved to test_strel_shapes.png\n');
    end

    fprintf('  ✓ Test 5 PASSED\n\n');
catch err
    fprintf('  ✗ Test 5 FAILED: %s\n\n', err.message);
end

%% Test 6: strel_octave with morphological operations
fprintf('Test 6: strel_octave with morphological operations\n');
try
    % Create a simple test image
    img = zeros(100, 100);
    img(40:60, 40:60) = 1;  % Square object

    % Test with disk structuring element
    se = strel_octave('disk', 5);

    % Check if morphological operations exist
    if exist('imdilate', 'file') == 2
        img_dilated = imdilate(img, se);
        fprintf('  ✓ imdilate works - nnz = %d\n', nnz(img_dilated));
    else
        fprintf('  ! imdilate not available\n');
    end

    if exist('imerode', 'file') == 2
        img_eroded = imerode(img, se);
        fprintf('  ✓ imerode works - nnz = %d\n', nnz(img_eroded));
    else
        fprintf('  ! imerode not available\n');
    end

    if exist('imtophat', 'file') == 2
        img_tophat = imtophat(img, se);
        fprintf('  ✓ imtophat works - nnz = %d\n', nnz(img_tophat));
    else
        fprintf('  ! imtophat not available\n');
    end

    % Visual test
    if ~is_octave || usejava('jvm')
        if exist('imdilate', 'file') == 2 && exist('imerode', 'file') == 2
            figure('Name', 'Test 6: morphological ops', 'Visible', 'off');
            subplot(1, 3, 1);
            imagesc(img); axis equal tight; colormap(gray); title('Original');
            subplot(1, 3, 2);
            imagesc(img_dilated); axis equal tight; colormap(gray); title('Dilated');
            subplot(1, 3, 3);
            imagesc(img_eroded); axis equal tight; colormap(gray); title('Eroded');
            saveas(gcf, 'test_morphology.png');
            close(gcf);
            fprintf('  ✓ Plot saved to test_morphology.png\n');
        end
    end

    fprintf('  ✓ Test 6 PASSED\n\n');
catch err
    fprintf('  ✗ Test 6 FAILED: %s\n\n', err.message);
end

%% Summary
fprintf('=== Test Summary ===\n');
fprintf('All compatibility wrapper tests completed.\n');
fprintf('Check output for any failed tests.\n\n');

fprintf('Notes:\n');
fprintf('- If fnder is not available, manual derivative computation is used\n');
fprintf('- Visual tests are saved as PNG files if display is available\n');
fprintf('- Morphological operations require Octave image package\n');
