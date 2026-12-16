# Appendix E — Annotated reading list

*Read this page online: [https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/e-reading-list/](https://gokaran-shukla.github.io/strongly-correlated-systems/appendices/e-reading-list/) · Course home: [https://gokaran-shukla.github.io/strongly-correlated-systems/](https://gokaran-shukla.github.io/strongly-correlated-systems/)*

This list is deliberately selective: textbooks and classic reviews that have shaped the field and that a research scientist in correlated electrons is expected to know. Each entry says what it is good for. Research papers on specific materials are cited in the chapters; for current work, search arXiv (cond-mat.str-el, cond-mat.supr-con) and read the most recent reviews, because the field moves quickly.

!!! tip "Suggested reading paths"
    - **Foundations in one semester:** Bruus and Flensberg → Coleman (selected chapters) → Fazekas (Hubbard and Heisenberg chapters) → Georges et al. (1996).
    - **Field-theory track:** Altland and Simons → Negele and Orland → Sachdev → Fradkin or Wen.
    - **Computational track:** Martin, Reining and Ceperley → Gubernatis, Kawashima and Werner or Becca and Sorella → Schollwöck (2011) → Kotliar et al. (2006) → Marzari et al. (2012).
    - **Kagome and frustration track:** Lacroix, Mendels and Mila → Savary and Balents (2017) → Neupert et al. (2022) → the references of [Chapter 23](../chapters/ch23-frustration.md), [Chapter 24](../chapters/ch24-spin-liquids.md) and [Chapter 29](../chapters/ch29-kagome-metals.md).

## E.1 Many-body theory: textbooks

- **H. Bruus and K. Flensberg, *Many-Body Quantum Theory in Condensed Matter Physics: An Introduction* (Oxford University Press, 2004).** The clearest first course on second quantisation, Green's functions, Matsubara sums, Feynman diagrams and linear response, with many solved exercises. Best companion to [Chapters 1](../chapters/ch01-second-quantisation.md)–[5](../chapters/ch05-fermi-liquid.md).
- **P. Coleman, *Introduction to Many-Body Physics* (Cambridge University Press, 2015).** Modern, physically motivated treatment from Green's functions through Fermi liquids, the Kondo effect, heavy fermions, large-$N$ methods and superconductivity. Excellent on the Kondo lattice ([Chapter 27](../chapters/ch27-heavy-fermions.md)).
- **A. Altland and B. Simons, *Condensed Matter Field Theory* (Cambridge University Press, 2nd ed. 2010).** Functional-integral methods, Hubbard–Stratonovich, renormalisation group, with problems. The reference for Appendix A's Gaussian and Grassmann integrals.
- **G. D. Mahan, *Many-Particle Physics* (Kluwer Academic/Plenum, 3rd ed. 2000).** Encyclopaedic; the place to look up a diagrammatic result, an electron–phonon formula or a transport derivation.
- **J. W. Negele and H. Orland, *Quantum Many-Particle Systems* (Addison-Wesley, 1988).** Careful coherent-state path integrals and their perturbation theory; demanding but precise.
- **A. L. Fetter and J. D. Walecka, *Quantum Theory of Many-Particle Systems* (McGraw-Hill, 1971).** The classic zero- and finite-temperature diagrammatic formalism.
- **A. A. Abrikosov, L. P. Gorkov and I. E. Dzyaloshinski, *Methods of Quantum Field Theory in Statistical Physics* (Dover reprint).** The original Green's-function treatment of Fermi liquids and superconductivity; concise and still useful.
- **D. Pines and P. Nozières, *The Theory of Quantum Liquids* (W. A. Benjamin, 1966); G. Baym and C. Pethick, *Landau Fermi-Liquid Theory* (Wiley, 1991).** Landau Fermi-liquid theory from the masters ([Chapter 5](../chapters/ch05-fermi-liquid.md)).
- **R. M. Martin, L. Reining and D. M. Ceperley, *Interacting Electrons: Theory and Computational Approaches* (Cambridge University Press, 2016).** Bridges many-body theory and computation: GW, DMFT, QMC, with materials applications.

## E.2 Correlated electrons and magnetism: textbooks and monographs

- **P. Fazekas, *Lecture Notes on Electron Correlation and Magnetism* (World Scientific, 1999).** The best single book for this course's core: Hubbard model, Mott transition, Gutzwiller approximation, superexchange and $t$-$J$ model, Kondo physics, frustrated magnets. Read it alongside [Chapters 6, 7, 13 and 25](../chapters/ch06-hubbard-model.md).
- **A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994).** Spin-wave theory, Schwinger bosons, large-$S$ and large-$N$ path integrals for magnets.
- **N. Nagaosa, *Quantum Field Theory in Strongly Correlated Electronic Systems* (Springer, 1999).** Compact field-theory treatment of the Hubbard model, slave particles and gauge fields.
- **X.-G. Wen, *Quantum Field Theory of Many-Body Systems* (Oxford University Press, 2004).** Topological order, projective symmetry groups and the classification of spin liquids ([Chapter 24](../chapters/ch24-spin-liquids.md)).
- **E. Fradkin, *Field Theories of Condensed Matter Physics* (Cambridge University Press, 2nd ed. 2013).** Bosonisation, gauge theories, topological phases, with a strong emphasis on correlated systems.
- **S. Sachdev, *Quantum Phase Transitions* (Cambridge University Press, 2nd ed. 2011).** Quantum criticality, scaling, and the theory behind non-Fermi liquids and strange metals.
- **T. Giamarchi, *Quantum Physics in One Dimension* (Oxford University Press, 2004).** Bosonisation and Luttinger liquids; essential background for the finite-size scaling of Chapter 34.
- **F. H. L. Essler, H. Frahm, F. Göhmann, A. Klümper and V. E. Korepin, *The One-Dimensional Hubbard Model* (Cambridge University Press, 2005).** The exact solution in full.
- **A. C. Hewson, *The Kondo Problem to Heavy Fermions* (Cambridge University Press, 1993).** The definitive monograph on the Anderson and Kondo models ([Chapter 8](../chapters/ch08-anderson-kondo.md)).
- **C. Lacroix, P. Mendels and F. Mila (eds), *Introduction to Frustrated Magnetism* (Springer, 2011).** Pedagogical chapters by leading authors on kagome, pyrochlore and triangular magnets ([Chapter 23](../chapters/ch23-frustration.md)).
- **M. Tinkham, *Introduction to Superconductivity* (McGraw-Hill, 2nd ed. 1996).** BCS and Ginzburg–Landau theory; the baseline for [Chapter 20](../chapters/ch20-unconventional-sc.md).
- **B. A. Bernevig with T. L. Hughes, *Topological Insulators and Topological Superconductors* (Princeton University Press, 2013).** Band topology needed for [Chapter 31](../chapters/ch31-topology-correlations.md).

## E.3 Computational methods: books and reviews

- **J. Gubernatis, N. Kawashima and P. Werner, *Quantum Monte Carlo Methods: Algorithms for Lattice Models* (Cambridge University Press, 2016)** and **F. Becca and S. Sorella, *Quantum Monte Carlo Approaches for Correlated Systems* (Cambridge University Press, 2017).** Determinant, world-line, continuous-time and variational QMC ([Chapter 11](../chapters/ch11-quantum-monte-carlo.md)).
- **R. Blankenbecler, D. J. Scalapino and R. L. Sugar, *Phys. Rev. D* 24, 2278 (1981); J. E. Hirsch, *Phys. Rev. B* 28, 4059 (1983).** The determinant QMC algorithm and the discrete Hubbard–Stratonovich transformation.
- **W. M. C. Foulkes, L. Mitas, R. J. Needs and G. Rajagopal, *Rev. Mod. Phys.* 73, 33 (2001).** Continuum QMC for solids.
- **E. Gull, A. J. Millis, A. I. Lichtenstein, A. N. Rubtsov, M. Troyer and P. Werner, *Rev. Mod. Phys.* 83, 349 (2011).** Continuous-time QMC impurity solvers.
- **S. R. White, *Phys. Rev. Lett.* 69, 2863 (1992); U. Schollwöck, *Rev. Mod. Phys.* 77, 259 (2005) and *Ann. Phys.* 326, 96 (2011); R. Orús, *Ann. Phys.* 349, 117 (2014).** DMRG, its MPS formulation, and tensor networks ([Chapter 12](../chapters/ch12-dmrg-tensor-networks.md)).
- **E. Dagotto, *Rev. Mod. Phys.* 66, 763 (1994).** Correlated electrons in high-$T_c$ materials with a strong exact-diagonalisation component ([Chapter 10](../chapters/ch10-exact-diagonalisation.md)).
- **M. Jarrell and J. E. Gubernatis, *Phys. Rep.* 269, 133 (1996).** Maximum-entropy analytic continuation (Appendix A).
- **G. Carleo and M. Troyer, *Science* 355, 602 (2017); G. Carleo et al., *Rev. Mod. Phys.* 91, 045002 (2019).** Neural-network quantum states; machine learning across the physical sciences.

## E.4 DMFT, embedding and ab initio downfolding

- **W. Metzner and D. Vollhardt, *Phys. Rev. Lett.* 62, 324 (1989).** The limit of infinite dimensions that underlies DMFT.
- **A. Georges, G. Kotliar, W. Krauth and M. J. Rozenberg, *Rev. Mod. Phys.* 68, 13 (1996).** The DMFT review: derivation, impurity solvers, Mott transition. Required reading for [Chapter 14](../chapters/ch14-dmft.md).
- **G. Kotliar, S. Y. Savrasov, K. Haule, V. S. Oudovenko, O. Parcollet and C. A. Marianetti, *Rev. Mod. Phys.* 78, 865 (2006).** DFT+DMFT electronic structure; double counting, spectral functions, total energies ([Chapter 16](../chapters/ch16-ab-initio-downfolding.md)).
- **T. Maier, M. Jarrell, T. Pruschke and M. H. Hettler, *Rev. Mod. Phys.* 77, 1027 (2005).** Cluster extensions of DMFT (DCA, CDMFT).
- **G. Rohringer, H. Hafermann, A. Toschi, A. A. Katanin, A. E. Antipov, M. I. Katsnelson, A. I. Lichtenstein, A. N. Rubtsov and K. Held, *Rev. Mod. Phys.* 90, 025003 (2018).** Diagrammatic extensions of DMFT: DΓA, dual fermions and relatives ([Chapter 15](../chapters/ch15-beyond-dmft.md)).
- **N. Marzari, A. A. Mostofi, J. R. Yates, I. Souza and D. Vanderbilt, *Rev. Mod. Phys.* 84, 1419 (2012).** Maximally localised Wannier functions — the basis of every downfolded model in this course.
- **F. Aryasetiawan, M. Imada, A. Georges, G. Kotliar, S. Biermann and A. I. Lichtenstein, *Phys. Rev. B* 70, 195104 (2004).** The constrained RPA for $U$ and $J$.
- **V. I. Anisimov, J. Zaanen and O. K. Andersen, *Phys. Rev. B* 44, 943 (1991).** DFT+U.
- **E. Pavarini, E. Koch, D. Vollhardt and A. Lichtenstein (eds), *The LDA+DMFT Approach to Strongly Correlated Materials* (Forschungszentrum Jülich, 2011)** and the later volumes of the same Jülich autumn-school series. Freely available lecture notes by method developers; excellent for practitioners.
- **G. Kotliar and A. E. Ruckenstein, *Phys. Rev. Lett.* 57, 1362 (1986); F. Lechermann, A. Georges, G. Kotliar and O. Parcollet, *Phys. Rev. B* 76, 155102 (2007).** Slave bosons and their rotationally invariant generalisation (RISB, [Chapter 13](../chapters/ch13-slave-particles.md)).

## E.5 Models, instabilities and the renormalisation group

- **J. Hubbard, *Proc. R. Soc. London A* 276, 238 (1963); M. C. Gutzwiller, *Phys. Rev. Lett.* 10, 159 (1963); J. Kanamori, *Prog. Theor. Phys.* 30, 275 (1963).** The three founding papers of the Hubbard model.
- **E. H. Lieb and F. Y. Wu, *Phys. Rev. Lett.* 20, 1445 (1968).** Exact solution of the 1D Hubbard model: no Mott transition at finite $U$ in 1D.
- **M. Imada, A. Fujimori and Y. Tokura, *Rev. Mod. Phys.* 70, 1039 (1998).** Metal–insulator transitions: the standard review of Mott physics in transition-metal oxides ([Chapter 25](../chapters/ch25-mott-physics.md)).
- **D. Vollhardt, *Rev. Mod. Phys.* 56, 99 (1984).** Normal $^3$He as an almost localised Fermi liquid; the Gutzwiller/Brinkman–Rice picture.
- **W. Metzner, M. Salmhofer, C. Honerkamp, V. Meden and K. Schönhammer, *Rev. Mod. Phys.* 84, 299 (2012).** The functional renormalisation group for interacting fermions ([Chapter 18](../chapters/ch18-functional-rg.md)).
- **C. Husemann and M. Salmhofer, *Phys. Rev. B* 79, 195125 (2009).** The channel-decomposed vertex parametrisation that underlies truncated-unity FRG.
- **E. Fradkin, S. A. Kivelson and J. M. Tranquada, *Rev. Mod. Phys.* 87, 457 (2015).** Intertwined orders, stripes and pair-density waves ([Chapter 21](../chapters/ch21-nematic-intertwined.md)).

## E.6 Superconductivity and materials families

- **M. Sigrist and K. Ueda, *Rev. Mod. Phys.* 63, 239 (1991).** Symmetry classification of unconventional superconductivity (Appendix B).
- **D. J. Scalapino, *Rev. Mod. Phys.* 84, 1383 (2012).** Spin-fluctuation pairing as a common thread in cuprates, pnictides and heavy fermions.
- **P. A. Lee, N. Nagaosa and X.-G. Wen, *Rev. Mod. Phys.* 78, 17 (2006); P. W. Anderson, *Science* 235, 1196 (1987); F. C. Zhang and T. M. Rice, *Phys. Rev. B* 37, 3759 (1988).** Doping a Mott insulator, RVB, and the Zhang–Rice singlet ([Chapter 28](../chapters/ch28-cuprates-nickelates.md)).
- **B. Keimer, S. A. Kivelson, M. R. Norman, S. Uchida and J. Zaanen, *Nature* 518, 179 (2015).** Overview of cuprate phenomenology.
- **A. P. Mackenzie and Y. Maeno, *Rev. Mod. Phys.* 75, 657 (2003).** Sr2RuO4 (read with the later NMR revision discussed in [Chapter 26](../chapters/ch26-hunds-metals.md)).
- **G. R. Stewart, *Rev. Mod. Phys.* 83, 1589 (2011).** Iron-based superconductors.
- **G. R. Stewart, *Rev. Mod. Phys.* 56, 755 (1984); H. v. Löhneysen, A. Rosch, M. Vojta and P. Wölfle, *Rev. Mod. Phys.* 79, 1015 (2007).** Heavy fermions and Fermi-liquid instabilities at magnetic quantum critical points ([Chapter 27](../chapters/ch27-heavy-fermions.md)).
- **A. Georges, L. de' Medici and J. Mravlje, *Annu. Rev. Condens. Matter Phys.* 4, 137 (2013).** Hund's metals ([Chapter 26](../chapters/ch26-hunds-metals.md)).
- **T. Neupert, M. M. Denner, J.-X. Yin, R. Thomale and M. Z. Hasan, *Nature Physics* 18, 137 (2022).** Charge order and superconductivity in kagome materials ([Chapter 29](../chapters/ch29-kagome-metals.md)).
- **E. Y. Andrei and A. H. MacDonald, *Nature Materials* 19, 1265 (2020); L. Balents, C. R. Dean, D. K. Efetov and A. F. Young, *Nature Physics* 16, 725 (2020).** Moiré and flat-band superconductivity and correlations ([Chapter 30](../chapters/ch30-moire-flat-bands.md)).
- **L. Šmejkal, J. Sinova and T. Jungwirth, *Phys. Rev. X* 12, 040501 (2022).** Altermagnetism: the research landscape.
- **W. Witczak-Krempa, G. Chen, Y. B. Kim and L. Balents, *Annu. Rev. Condens. Matter Phys.* 5, 57 (2014).** Correlations with strong spin–orbit coupling (iridates, [Chapter 31](../chapters/ch31-topology-correlations.md)).

## E.7 Frustration and spin liquids

- **L. Balents, *Nature* 464, 199 (2010).** Short, readable introduction to spin liquids.
- **L. Savary and L. Balents, *Rep. Prog. Phys.* 80, 016502 (2017); Y. Zhou, K. Kanoda and T.-K. Ng, *Rev. Mod. Phys.* 89, 025003 (2017).** Comprehensive reviews of theory and candidate materials ([Chapter 24](../chapters/ch24-spin-liquids.md)).
- **A. Kitaev, *Ann. Phys.* 321, 2 (2006).** The exactly solvable honeycomb model with anyonic excitations.

## E.8 Spectroscopy and transport

- **A. Damascelli, Z. Hussain and Z.-X. Shen, *Rev. Mod. Phys.* 75, 473 (2003).** ARPES of the cuprates; matrix elements and self-energy analysis ([Chapter 32](../chapters/ch32-spectroscopy.md)).
- **Ø. Fischer, M. Kugler, I. Maggio-Aprile, C. Berthod and C. Renner, *Rev. Mod. Phys.* 79, 353 (2007).** STM/STS of high-temperature superconductors.
- **D. N. Basov, R. D. Averitt, D. van der Marel, M. Dressel and K. Haule, *Rev. Mod. Phys.* 83, 471 (2011).** Optical spectroscopy of correlated materials.
- **L. J. P. Ament, M. van Veenendaal, T. P. Devereaux, J. P. Hill and J. van den Brink, *Rev. Mod. Phys.* 83, 705 (2011).** Resonant inelastic x-ray scattering.
- **S. A. Hartnoll and A. P. Mackenzie, *Rev. Mod. Phys.* 94, 041002 (2022); D. Chowdhury, A. Georges, O. Parcollet and S. Sachdev, *Rev. Mod. Phys.* 94, 035004 (2022).** Planckian dissipation and SYK models of strange metals ([Chapter 33](../chapters/ch33-transport-strange-metals.md)).

## E.9 Symmetry, statistics and good practice

- **M. S. Dresselhaus, G. Dresselhaus and A. Jorio, *Group Theory: Application to the Physics of Condensed Matter* (Springer, 2008); C. J. Bradley and A. P. Cracknell, *The Mathematical Theory of Symmetry in Solids* (Oxford University Press, 1972).** Point and space groups, double groups (Appendix B).
- **H. Flyvbjerg and H. G. Petersen, *J. Chem. Phys.* 91, 461 (1989); U. Wolff, *Comput. Phys. Commun.* 156, 143 (2004); B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap* (Chapman & Hall, 1993).** Blocking, autocorrelation analysis and resampling ([Chapter 34](../chapters/ch34-research-frontiers.md)).
- **M. D. Wilkinson et al., *Scientific Data* 3, 160018 (2016).** The FAIR principles for research data.
