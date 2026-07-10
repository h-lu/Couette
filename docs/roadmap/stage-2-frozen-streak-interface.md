# 阶段 2：冻结 streak 计算与验证接口

目标 profile 为

$$
U_A(y,z)e_1=\bigl(y+A\phi(y)\cos(\beta z),0,0\bigr).
$$

任何候选失稳结果必须绑定到可由 $O(\nu)$ 流向无关初值生成的精确轨道，而不是任意指定 profile。

## 输入合同

- profile 生成器：$R_0\mapsto S(\tau_*,y,z)$；
- 区域、周期、对称性和函数空间；
- 黏性 $\nu$、流向波数 $k$、spanwise 波数集合；
- profile 的离散表示及解析/区间误差界；
- 线性化算子 $L_{\nu,S}$ 的定义域与边界条件。

## 候选输出

```text
profile.json              profile 参数与可达轨道信息
discretization.json       基、截断、精度和对称子空间
eigenpair.npz             候选特征值、右/左特征向量
residual.json             离散残差与范数
spectral_isolation.json   轮廓、间隙和 resolvent 界
tail_bound.json           无限维截断余项
uniformity.json           常数对 ν 的依赖
```

## 升级为严格谱结论的条件

1. 候选特征值满足 $\operatorname{Re}\lambda_\nu\ge c_0>0$；
2. 残差、谱隔离和无限维尾项形成闭合后验不等式；
3. 左右特征向量或 Riesz 投影的条件数有显式控制；
4. $c_0$ 与所需投影界在目标 $\nu$ 区间内一致；
5. profile 可达性误差小于谱稳定半径；
6. 所有对称性约束与原 Navier–Stokes 动力学相容。

**数值证据。** 未满足上述后验条件的特征值只能称为候选谱点。

**工作猜想。** 即使冻结谱结论成立，仍需阶段 3 的非自治演化算子增长下界；冻结特征值不能替代
动态证明。
