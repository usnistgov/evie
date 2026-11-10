function [ambig, pr_reject, pr_accept] = decision_land(r_vals, nre_vals, MMD, rslt)
%DECISION_LAND  Compute acceptance/rejection probabilities and ambiguity.
%
%   [AMBIG, PR_REJECT, PR_ACCEPT] = DECISION_LAND(R_VALS, NRE_VALS, MMD, RSLT)
%   loops over MMD responses, aggregates binary accept/reject outcomes across
%   quadrature discretizations, corrects for missing data (NaN entries),
%   and returns the ambiguity metric defined as 4*pr_accept.*pr_reject.
%
%   Inputs:
%     r_vals   - Vector of r-values (dimensionality parameter).
%     nre_vals - Vector of n-values (quadrature points).
%     MMD      - 3-D array of MMD statistics (r x n x responses).
%     rslt     - 3-D logical array of decision outcomes (1 = fail to reject).
%
%   Outputs:
%     ambig     - Matrix of ambiguity values (length(r_vals) x responses).
%     pr_reject - Probability of reject decisions for each r-value and
%                 MMD slice.
%     pr_accept - Probability of failure-to-reject decisions for each
%                 r-value and MMD slice.
%
%   Example:
%     [ambig, pr_reject, pr_accept] = decision_land(r_vals, nre_vals, MMD, rslt);
%
%   See also:
%     plot_decision, plot_study1, plot_study2
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% preallocate
pr_reject = zeros(length(r_vals),size(MMD,3)); 
pr_accept = zeros(length(r_vals),size(MMD,3)); 
ambig = zeros(length(r_vals),size(MMD,3));
% loop over MMD responses
for ii=1:size(MMD,3)
    % sum binary response over discretization "trials"
    % (the preallocation above already zeroes every response column; the old
    % in-loop re-zeroing clobbered earlier responses' pr columns — Python
    % twin evie.mmd.decision_land never had the bug)
    for i = 1:length(r_vals)
        pr_accept(i,ii) = sum(rslt(i,~isnan(rslt(i,:,ii)),ii));
        pr_reject(i,ii) = sum(1-rslt(i,~isnan(rslt(i,:,ii)),ii));
    end
    % correct for constrained cases
    pr_accept(:,ii) = pr_accept(:,ii)./(length(nre_vals)*ones(length(r_vals),1) - sum(isnan(rslt(:,:,ii)),2));
    pr_reject(:,ii) = pr_reject(:,ii)./(length(nre_vals)*ones(length(r_vals),1) - sum(isnan(rslt(:,:,ii)),2));
    % compute ambiguity
    ambig(:,ii) = 4*pr_accept(:,ii).*pr_reject(:,ii);
end