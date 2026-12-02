"""Algorithm 1 (one SEQUEL pretraining step) in LaTeX (algorithm/algpseudocode) and plain-text form."""
LATEX = r"""
\begin{algorithm}[t]
\caption{One SEQUEL pretraining step}\label{alg1}
\begin{algorithmic}[1]
\Require Index ECGs $\{\mathbf{x}^{c}_i\}_{i=1}^{B}$, prior ECGs $\{\mathbf{x}^{p}_i\}$ of the same patients with elapsed times $\{\Delta t_i\}$; report embeddings $\mathbf{r}$, concept sets $C$, measurements $\boldsymbol{\mu}$ with masks $\boldsymbol{\omega}$; encoder $E$; heads $g_{\mathrm{e}}, g_{\mathrm{t}}, f, g_{\mathrm{p}}, h$; loss weights $\lambda$
\State Sample the index lead set: $\mathcal{S}\gets\{1,\dots,12\}$ with probability 0.4, otherwise a reduced set
\State Sample mask positions $\mathcal{M}^{c},\mathcal{M}^{p}$ (30\% of lead--time patches)
\State $(\mathbf{z}^{\mathrm{tr},c},\mathbf{z}^{\mathrm{st},c},\hat{\mathbf{x}}^{c})\gets E(\mathbf{x}^{c}_{\mathcal{S}};\mathcal{M}^{c})$; \quad $(\mathbf{z}^{\mathrm{tr},p},\mathbf{z}^{\mathrm{st},p},\hat{\mathbf{x}}^{p})\gets E(\mathbf{x}^{p};\mathcal{M}^{p})$ \Comment{Eqs.~(1)--(2)}
\State $\mathcal{L}_{\mathrm{rec}}$ from $\hat{\mathbf{x}}^{c},\hat{\mathbf{x}}^{p}$ \Comment{Eq.~(4)}
\State $\mathcal{L}_{\mathrm{rep}}$ from $g_{\mathrm{e}}(\mathbf{z}^{\mathrm{st}}),\,g_{\mathrm{t}}(\mathbf{r})$ and soft targets $T$ \Comment{Eqs.~(5a)--(5b)}
\State $\mathcal{L}_{\mathrm{meas}}$ from $f([\mathbf{z}^{\mathrm{tr}};\mathbf{z}^{\mathrm{st}}])$, $\boldsymbol{\mu}$, $\boldsymbol{\omega}$ \Comment{Eq.~(6)}
\State $\mathcal{L}_{\mathrm{tr}}$ from $g_{\mathrm{p}}(\mathbf{z}^{\mathrm{tr},c}),\,g_{\mathrm{p}}(\mathbf{z}^{\mathrm{tr},p})$ \Comment{Eq.~(7)}
\State $\mathcal{L}_{\Delta}$ from $h(\mathbf{z}^{\mathrm{st},c},\mathbf{z}^{\mathrm{st},p},\boldsymbol{\psi}(\Delta t))$ and concept changes $\mathbf{y}^{\mathrm{new}},\mathbf{y}^{\mathrm{res}},y^{\mathrm{any}}$ \Comment{Eqs.~(8a)--(9)}
\If{$\mathcal{S}\neq\{1,\dots,12\}$}
  \State $(\mathbf{z}^{\mathrm{tr}}_{12},\mathbf{z}^{\mathrm{st}}_{12})\gets\mathrm{sg}\big(E(\mathbf{x}^{c};\varnothing)\big)$; \quad $\mathcal{L}_{\mathrm{dist}}$ \Comment{Eq.~(10)}
\Else
  \State $\mathcal{L}_{\mathrm{dist}}\gets0$
\EndIf
\State $\mathcal{L}_{\mathrm{dec}}$ from $\mathbf{z}^{\mathrm{tr}},\mathbf{z}^{\mathrm{st}}$ \Comment{Eq.~(11)}
\State Update all parameters with AdamW on $\mathcal{L}$ (Eq.~(3)), clipping the gradient norm at 1.0
\end{algorithmic}
\end{algorithm}
"""
TEXT = """**Algorithm 1 | One SEQUEL pretraining step.**
*Input:* index ECGs $\\{\\mathbf{x}^{c}_i\\}_{i=1}^{B}$, prior ECGs $\\{\\mathbf{x}^{p}_i\\}$ of the same patients with elapsed times $\\{\\Delta t_i\\}$; report embeddings $\\mathbf{r}$, concept sets $C$, measurements $\\boldsymbol{\\mu}$ with masks $\\boldsymbol{\\omega}$; encoder $E$; heads $g_{\\mathrm{e}}, g_{\\mathrm{t}}, f, g_{\\mathrm{p}}, h$; weights $\\lambda$.
1. Sample the index lead set $\\mathcal{S}$ (all 12 leads with probability 0·4, otherwise a reduced set) and mask positions $\\mathcal{M}^{c},\\mathcal{M}^{p}$ (30% of patches).
2. Encode $\\mathbf{x}^{c}_{\\mathcal{S}}$ and the 12-lead $\\mathbf{x}^{p}$ with $E$ (Eqs. 1–2) to obtain trait and state embeddings and reconstructions.
3. Compute $\\mathcal{L}_{\\mathrm{rec}}$ (Eq. 4), $\\mathcal{L}_{\\mathrm{rep}}$ (Eqs. 5a–5b), $\\mathcal{L}_{\\mathrm{meas}}$ (Eq. 6) and $\\mathcal{L}_{\\mathrm{tr}}$ (Eq. 7).
4. Compute the change logits from $h(\\mathbf{z}^{\\mathrm{st},c},\\mathbf{z}^{\\mathrm{st},p},\\boldsymbol{\\psi}(\\Delta t))$ and $\\mathcal{L}_{\\Delta}$ (Eqs. 8a–9).
5. If $\\mathcal{S}$ is reduced, encode the unmasked 12-lead $\\mathbf{x}^{c}$ without gradient and compute $\\mathcal{L}_{\\mathrm{dist}}$ (Eq. 10); otherwise $\\mathcal{L}_{\\mathrm{dist}}=0$.
6. Compute $\\mathcal{L}_{\\mathrm{dec}}$ (Eq. 11) and update all parameters with AdamW on $\\mathcal{L}$ (Eq. 3), clipping the gradient norm at 1·0.
"""
