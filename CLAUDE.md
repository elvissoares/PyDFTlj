# CLAUDE.md — PyDFTlj

Instruções para o Claude ao trabalhar neste repositório. Objetivo atual: desenvolver um **solver radial (simetria esférica) para o cDFT**, ao lado do solver 3D existente.

## Modo de trabalho (obrigatório)

- Trabalhamos como parceiros de pesquisa. O Claude **pode implementar diretamente** no repositório (código, testes e notebooks do solver radial).
- O trabalho avança em etapas pequenas e fechadas. Cada etapa termina com os testes correspondentes escritos e executados, e com um resumo curto: o que mudou, quais arquivos, como rodar os testes e o resultado obtido (incluindo falhas e o que não foi testado).
- **Ponto de parada obrigatório**: depois de entregar uma etapa, parar. O Elvis confere os testes e dá o ok; só então a etapa seguinte começa. Não encadear etapas por conta própria, mesmo que a seguinte pareça óbvia.
- Se um teste falhar ou o resultado contrariar o esperado, relatar como está, sem afrouxar tolerâncias nem alterar o teste para fazê-lo passar.
- Ao fim de cada etapa, perguntar qual é o próximo passo. Opções podem ser oferecidas, com prós e contras, mas a escolha é dele.
- Decisões numéricas ou físicas ainda não tomadas (seção "Decisões em aberto") não devem ser assumidas em silêncio: apresentar as alternativas e esperar.
- Não fazer commit, push, mudança de versão ou de dependências sem pedido.
- Não "consertar" de passagem o que não foi pedido (nomes com erro de grafia como `sigmaLancsoz` e `weigthed_densities` fazem parte da API atual).
- Referências bibliográficas sempre com DOI ou URL.
- Conversa em português; código, comentários, docstrings e mensagens de log em inglês, como no restante do pacote.

## O repositório

```
pydftlj/
  dft.py        classe DFT: solver 3D periódico por FFT (PyTorch, CPU ou GPU)
  eos.py        HSEOS, LJEOS (MBWR/JZG), LJcutEOS, PeTSEOS, BHdiameter, PeTSdiameter, VLE/espinodais/ponto crítico
  aux.py        pesos FMT no espaço de Fourier (w3FT, w2FT), phi1..3, núcleo atrativo (uattFT_quadrature, lj3dFT, uatt_moments)
  optimizer.py  Optimizer (base), Picard, Anderson, FIRE, ABC-FIRE
tests/test_eos.py
examples/       notebooks Example1..7 (diagrama de fases, parede dura, g(r), adsorção em MOFs, interface líquido-vapor)
```

**Ambiente (obrigatório)**: o pydftlj e suas dependências (torch incluído) estão no ambiente conda `torchenv`. Antes de executar qualquer programa que use o pacote (scripts, testes, notebooks), ativar o ambiente:

```sh
conda activate torchenv
```

- Cada comando de shell roda em um processo novo, então a ativação não persiste entre chamadas: usar `conda activate torchenv && <comando>` na mesma linha, ou `conda run -n torchenv <comando>`.
- Se `conda activate` falhar por o shell não estar inicializado, rodar antes `source "$(conda info --base)/etc/profile.d/conda.sh"`.
- Os notebooks usam o kernel `torchenv` (é o que está nos metadados do `Example7`); executá-los com esse kernel.
- Não instalar torch nem outras dependências fora do `torchenv`, e não criar outro ambiente, sem pedido. Se faltar um pacote no `torchenv`, avisar o Elvis em vez de instalar.

Comandos (dentro do `torchenv`):

```sh
pip install -e .
python -m pytest tests/test_eos.py
```

Dependências: numpy, scipy, pandas, matplotlib, scienceplots, torch. `pydftlj/dynamics.py` está no `.gitignore` (arquivo local, não versionado).

### Como o solver 3D funciona (referência para o radial)

- Unidades reduzidas (sigma, epsilon, kT). Funcionais: `RF`, `WBI`, `WBII` e versões `a*`, opcionalmente `+MFA`, `+WDA` ou `+MMFA`. EoS do termo de correlação: `JZG`, `JZG-Johnson`, `JZG-BH`, `PeTS`.
- Ordem de chamadas: `DFT(...)` → `set_gridsize`/`set_number_of_gridpoints` → `set_fluid_properties` → `set_geometry` → `set_temperature` (cria pesos e campos em `_create_system`) → `set_bulk_density` ou `set_number_of_particles` → `set_initial_condition` → `Optimizer.create(...).run()`.
- Variável de estado: `state = ln rho`. Resíduo: `compute_force() = -(ln rho - c1 - beta*mu + beta*Vext)`, zerado fora de `allowed`.
- Todas as convoluções são produtos em Fourier: `n_alpha = ifft(rho_hat * w_alpha_hat)`; `c1` é montado em Fourier em `_calculate_c1`.
- Pesos vetoriais: `w2vec_hat = -i K w3_hat`, ou seja, `n2vec = -grad n3`.
- MMFA: `F_att = 1/2 rho*(u_att ⊗ rho) + f_corr(rhobar)`, com `f_corr = f_EoS - f_HS - amft*rhobar^2/2` e `amft = u_att(k=0)` do núcleo em uso, de modo que o limite homogêneo seja exatamente a EoS.
- Núcleo atrativo padrão: `kernel='quadrature'` (LJ dividido em sigma, quadratura radial com h = 0.01 sigma, momento zero analítico, sem fator de Lanczos, extensão analítica além de 10 sigma quando não há cut-off). `MFA` usa sempre o mapa de duas Yukawas com divisão WCA.
- `lanczos=True` é o padrão, mas para interfaces livres (plana, bolhas, gotas) usa-se `lanczos=False`.
- `precision='double'` para tolerâncias apertadas e propriedades interfaciais. Propriedades de bulk são sempre calculadas em double.
- Ensemble canônico (`set_number_of_particles`): mu é o multiplicador de Lagrange de Lutsko & Lam, e a densidade é reescalada para N a cada atualização. É o modo usado para bolhas e gotas, que são pontos de sela no grande canônico.
- `radial_profile()` devolve a média esférica do perfil 3D: é a ponte natural para comparar 3D × radial.

### Interface exigida pelo `Optimizer`

Qualquer sistema novo precisa expor: `state`, `allowed`, `compute_force()`, `compute_energy()`, `apply_update()` e, opcionalmente, `Ngrideff`. O erro é a norma RMS de `force/(atol + rtol*|state|)` sobre os pontos ativos, **sem peso de volume**.

## Solver radial: escopo e motivação

Perfis `rho(r)` com simetria esférica: bolhas e gotas críticas do fluido LJ truncado e deslocado (LJTS), fluido em torno de uma partícula fixa (g(r) pelo método de Percus), cavidades e poros esféricos. O ganho sobre o 3D é de custo (1D em vez de N^3, permitindo dr pequeno e R_max grande em double) e de ausência de anisotropia de malha e de imagens periódicas.

O solver radial deve reproduzir **o mesmo funcional** do 3D (mesmos pesos, mesma divisão do potencial, mesma EoS, mesmo `amft`), para que qualquer diferença 3D × radial seja puramente numérica.

### Fatos da formulação que não dependem de escolha

- Para função radial, a transformada de Fourier 3D reduz-se a uma transformada seno:
  `f_hat(k) = (4*pi/k) * int_0^inf r f(r) sin(k r) dr`,
  `f(r) = 1/(2*pi^2 r) * int_0^inf k f_hat(k) sin(k r) dk`.
- As funções de `aux.py` (`w3FT`, `w2FT`, `uattFT_quadrature`, `lj3dFT`) recebem um tensor de `|k|` de qualquer forma, logo servem a uma malha 1D de k sem alteração.
- A densidade não decai a zero em R_max: a transformada precisa atuar sobre um desvio (por exemplo `rho - rho_ref`), com a parte uniforme tratada analiticamente pelos valores em k = 0 dos pesos.
- As densidades vetoriais têm só componente radial, `n2vec = n2r(r) r_hat`, com `n2r = -dn3/dr`. Em Fourier isso corresponde a uma transformada com j1 (combinação de seno e cosseno), não à transformada seno simples. Na contribuição vetorial a `c1` entra o sinal do adjunto; é o ponto mais sujeito a erro.
- Elemento de volume `4*pi*r^2 dr` em todas as integrais (N, F, Omega, mu a N fixo).
- r = 0 exige cuidado: `1/r` na transformada inversa e regularidade `d rho/dr = 0`.

### Decisões em aberto (a decidir pelo Elvis)

1. **Arquitetura**: (a) classe nova em módulo próprio, reutilizando `eos`, `aux` e `optimizer`; (b) opção de geometria dentro de `DFT`; (c) classe base comum com 3D e radial como subclasses.
2. **Método das convoluções**: (a) transformada seno rápida (DST), no espírito do 3D e do RISM; (b) quadratura no espaço real com os pesos esféricos analíticos; (c) híbrido (FMT no espaço real, termo atrativo em Fourier).
3. **Malha**: pontos em `r_i = i*dr` ou `r_i = (i+1/2)*dr`, tipo de DST correspondente, valor de dr e de R_max.
4. **Backend**: `torch` (não tem DST nativa: extensão ímpar + FFT) ou `scipy.fft.dst` em CPU, que para 1D pode bastar.
5. **Condição de contorno em R_max e ensemble**: bulk aberto com mu fixo; N fixo em volume esférico (e o que vale além de R_max); ou outro vínculo para estabilizar o agregado crítico. A célula esférica não é equivalente à caixa cúbica periódica do 3D, o que afeta a comparação a N fixo.
6. **Norma do resíduo**: manter a RMS sem peso do `Optimizer` ou ponderar por `r^2` (os pontos perto de r = 0 pesam pouco no volume e muito na norma atual).
7. **Componentes vetoriais**: derivada numérica de n3, transformada j1, ou forma no espaço real.
8. **Escopo dos funcionais na primeira versão**: só o caso em uso (por exemplo `WBI+MMFA`, núcleo de quadratura, `lanczos=False`) ou todos os do 3D, incluindo as versões `a*`.
9. **Potencial externo**: nenhum na primeira versão, ou já prever parede ou partícula fixa (necessário para o teste de g(r)).

### Validação (critérios de aceite propostos)

Nenhuma etapa é dada por concluída sem o teste correspondente e sem o ok do Elvis sobre ele.

1. **Limite homogêneo**: com `rho(r) = rho_b`, o solver deve dar `n_alpha` de bulk, `c1 = -beta*mu_exc` e `Omega = -p*V` na precisão de máquina (double).
2. **Consistência interna**: `c1` contra a derivada funcional numérica de `F_exc` (diferenças finitas em alguns pontos, incluindo perto de r = 0).
3. **Radial × 3D**: mesmo estado e mesmo funcional, comparar com `DFT.radial_profile()`; estudar a convergência em dr.
4. **g(r) por partícula-teste**: radial contra o 3D nos estados do `Example4` (ver a seção de exemplos de RDF abaixo); para esferas duras, também a regra de contato.
5. **Limite plano**: gota ou bolha grande deve recuperar gamma e o perfil da interface plana (`Example7`).
6. **Bolhas e gotas**: Laplace, `Delta p = 2*gamma/R_s`, e `Delta Omega` contra os resultados 3D e de simulação já usados no projeto.
7. Testes automáticos em `tests/`, no estilo de `tests/test_eos.py` (pytest, double, valores de referência citados na docstring).

### Exemplos de RDF: usar também o solver radial e comparar com o 3D

Tarefa pedida pelo Elvis, a executar quando o solver radial tiver passado nos testes 1 a 3 acima (com o ok dele):

- Modificar os exemplos que calculam a função de distribuição radial para que resolvam **o mesmo problema com os dois solvers**, 3D e radial, e comparem os resultados. Hoje o único é `examples/Example4-RadialDistributionFunction.ipynb` (partícula-teste de Percus com `Vext` = potencial LJ, funcionais `WBI+MFA`, `WBI+WDA` e `WBI+MMFA`, estados `kT = 2.934, rho_b = 0.450` e `kT = 2.888, rho_b = 0.850`, comparação com a MD de Verlet (1968), https://doi.org/10.1103/PhysRev.165.201). Se surgirem outros exemplos de RDF, vale o mesmo.
- Manter o cálculo 3D no notebook; o radial é acrescentado, não o substitui.
- Mesmos parâmetros físicos nos dois solvers: fluido, cut-off, funcional, EoS, núcleo, `lanczos`, precisão, kT e rho_b. No radial, dr e R_max podem ser melhores que os do 3D, mas deve haver ao menos uma rodada com dr igual ao `gridsize` do 3D para a comparação direta.
- Comparação a mostrar:
  - g(r) radial, g(r) 3D e dados de MD na mesma figura, para cada funcional;
  - g(r) do 3D obtido de duas formas: corte ao longo de um eixo (como hoje) e média esférica com `DFT.radial_profile()`, para separar a anisotropia de malha do erro de discretização;
  - diferença `g_radial - g_3D` em função de r, e seu máximo e RMS em tabela;
  - tempo de execução e número de iterações de cada solver.
- Discrepâncias entre radial e 3D são relatadas e investigadas, não escondidas por escolha de escala ou de intervalo no gráfico.
- O notebook modificado é entregue executado, com as saídas, e entra no mesmo ciclo de conferência e ok das demais etapas.

### Tarefa: atualizar o Example4 para a API nova e usar os dados de g(r) do repositório

Tarefa pedida pelo Elvis. Não depende do solver radial e é **pré-requisito** da comparação radial × 3D acima: entregar primeiro só com o 3D, como etapa própria.

**Parte 1: migração para a API atual.** O `examples/Example4-RadialDistributionFunction.ipynb` está na API antiga, que não existe mais em `dft.py`, e não roda com o pacote atual. Correspondência:

| API antiga (no notebook) | API atual |
|---|---|
| `DFT(ndim=3, functional=...)` | `DFT(functional=..., device=..., precision=..., lanczos=..., kernel=..., eos=...)` |
| `Set_FluidProperties(sigma, epsilon, cut_off)` | `set_fluid_properties(sigma, epsilon, cut_off, shift_cutoff)` |
| `Set_Gridsize(gridsize)` | `set_gridsize(gridsize)` |
| `Set_Geometry(box_dimensions=L)` | `set_geometry(lengths=(L, L, L))` (um escalar em `lengths` dá geometria plana, não caixa cúbica) |
| `Set_Temperature`, `Set_BulkDensity` | `set_temperature`, `set_bulk_density` |
| `Set_External_Potential(Vext)` | `set_external_potential(Vext)`, chamado **antes** de `set_temperature` (a região `allowed` é definida lá) |
| `Set_InitialCondition()` | `set_initial_condition(model=...)` |
| `Set_Solver_Equilibrium(solver='abc-fire', alpha, dt)` + `Calculate_Equilibrium()` | `Optimizer.create('fire', dft, mode='abc-fire', alpha=..., dt=...)` + `.run()` (também há `'anderson'` e `'picard'`) |

- Usar o `Example7-LJfluid-VaporLiquidInterface.ipynb` como modelo de estilo da API nova: função `make_dft(...)`, uma função que resolve um estado e devolve um dicionário, texto em inglês, seções numeradas e lista de referências com DOI no fim.
- Preservar a física do notebook original: partícula-teste de Percus com `Vext` = potencial LJ cortado em 5 sigma, `cut_off = 5*sigma` no fluido, caixa cúbica de `L = 12 sigma`, `gridsize = 0.1`, funcionais `WBI+MFA`, `WBI+WDA` e `WBI+MMFA`, e os dois estados já presentes (`kT = 2.934, rho_b = 0.450` e `kT = 2.888, rho_b = 0.850`).
- Os padrões da API mudaram desde a versão antiga (`kernel='quadrature'`, opções `lanczos`, `precision`, `eos`). As escolhas feitas na migração devem ficar explícitas no notebook e ser informadas ao Elvis, porque podem alterar as curvas em relação à versão antiga.
- Relatar convergência (`optimizer.converged`, número de iterações, erro final) de cada caso; caso não convergido é mostrado como tal.

**Parte 2: cálculos de exemplo com os dados de g(r) do repositório, no mesmo notebook.** Arquivos em `examples/data/MC/`:

| Arquivo | Conteúdo |
|---|---|
| `MCdata-radialdistribution-lennardjones-Verlet1968.xls` | LJ, MD de Verlet (1968), https://doi.org/10.1103/PhysRev.165.201. Abas `rhob=0.450` (kT = 1.552, 1.71, 2.934), `rhob=0.650` (kT = 0.900, 1.036, 3.669), `rhob=0.850` (kT = 0.658, 1.127, 2.202, 2.888), colunas `r` e `KT=...`. Há também a aba `Argon` (`KT=0.71-rhob=0.84`), com valores negativos: conferir o que ela contém e em que unidades antes de usar. A aba `Info` traz o BibTeX. |
| `MCdata-radialdistribution-lennardjones-Reatto1986.xls` | LJ perto do ponto triplo, Reatto, Levesque & Weis (1986), https://doi.org/10.1103/PhysRevA.33.3451. Aba `rhob=0.84-kT=0.75`, colunas `r/sigma`, `g(r)`, `c(r)`, `E(r)`, `q.sigma`, `S(q)`. |
| `lj-radialdistribution-rho0.84-T0.75.dat` | LJ em rho = 0.84, T = 0.75, duas colunas (r, g); o cabeçalho cita o DOI de Verlet (1968). |
| `MCdata-radialdistribution-hardsphere-Barker1971.xls` | Esferas duras, Barker & Henderson (1971). Aba `radialdistributionfunction` (colunas `r` e `rhob=0.2` a `rhob=0.9`) e aba `radialdistributionfunction_atsigma` (valor de contato `g(sigma)` por densidade). Conferir a referência completa e o DOI na aba `Info` do próprio arquivo, sem citar de memória. |

- Cada conjunto vira uma seção do notebook com o cálculo de DFT no mesmo estado termodinâmico e a figura DFT × simulação. O estado rho = 0.84, kT = 0.75 é um só cálculo comparado com os dois conjuntos (Reatto e o `.dat`).
- Esferas duras: funcional FMT puro (`functional='WBI'`, sem termo LJ), partícula-teste de esfera dura (`Vext` infinito para r < sigma); comparar o perfil e o valor de contato com a aba `_atsigma`.
- Os estados de Verlet de menor temperatura (`rhob=0.650` com kT = 0.900, e os próximos do ponto triplo) podem estar perto ou dentro da região de duas fases da EoS do funcional: verificar com `ljeos.coexistence(kT)` e dizer no notebook quando o bulk for metaestável.
- Se o custo do 3D (120^3 pontos por estado e por funcional) tornar inviável rodar todos os estados, propor ao Elvis um subconjunto antes de cortar; não reduzir caixa ou malha em silêncio.
- Não inventar nem reconstruir dados de simulação: só os arquivos do repositório.
- Entrega: notebook executado do início ao fim, com saídas, mais o resumo da etapa (convergência por caso, tempo, o que mudou em relação à versão antiga). Depois, parar e esperar o ok.

## Pontos de atenção no código atual

- `device='cuda'` é o padrão do construtor e cai para CPU com aviso quando não há GPU.
- `setup.py` declara a versão 1.0.1 e `pyproject.toml` a 1.0.3; o README cita PyFFTW, que não é dependência. Não alterar sem pedido.
- O README descreve "1D and 3D": o 1D atual é a caixa 3D com um ponto nas direções sem extensão (geometria plana), não o caso radial.
- Corte de `Vext`: `allowed = beta*Vext < 36.8`.

## Referências

- Roth, R. Fundamental measure theory for hard-sphere mixtures: a review. J. Phys.: Condens. Matter 22, 063102 (2010). https://doi.org/10.1088/0953-8984/22/6/063102
- Lutsko, J. F. & Lam, J. Classical density functional theory, unconstrained crystallization, and polymorphic behavior. Phys. Rev. E 98, 012604 (2018). https://doi.org/10.1103/PhysRevE.98.012604
- Soares, E. do A., Barreto, A. G. & Tavares, F. W. Fluid Phase Equilibria 574, 113887 (2023). https://doi.org/10.1016/j.fluid.2023.113887
- Johnson, J. K., Zollweg, J. A. & Gubbins, K. E. The Lennard-Jones equation of state revisited. Mol. Phys. 78, 591 (1993). https://doi.org/10.1080/00268979300100411
- Heier, M. et al. Equation of state for the Lennard-Jones truncated and shifted fluid with a cut-off radius of 2.5 sigma. Mol. Phys. 116, 2083 (2018). https://doi.org/10.1080/00268976.2018.1447153
