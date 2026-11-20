# الگوریتم دقیق اجرای موفق: چهار شبکه با حافظهٔ مقدار در Replay

این README اجرای کامل‌شدهٔ **۲۰ نوامبر ۲۰۲۶** روی `HalfCheetah-v5` را مستند می‌کند. فرمول‌ها با پیاده‌سازی محلی و تنظیمات ذخیره‌شدهٔ همان اجرا تطبیق داده شده‌اند. نام روش در کد `four_network_value_memory_ddpg_v1` است: دو Actor قطعی، دو Critic مستقل و حافظهٔ اسکالر برای مقدار bootstrap هر انتقال.

## ۱. هویت اجرا و نتیجهٔ ثبت‌شده

پوشهٔ دقیق اجرا نسبت به ریشهٔ پروژه:

```text
outputs/four_network/
  halfcheetah-four-network_value-memory-ddpg_500k_cuda_20261120_v1/
    20261120T133403410328Z_seed-1/
```

در ادامه این پوشه را `RUN` می‌نامیم. منابع نتیجه عبارت‌اند از `RUN/config.json`، `RUN/summary.json` و `RUN/metrics.csv`؛ تنظیمات ثبت‌شدهٔ اجرا نسبت به preset قابل‌ویرایش اولویت دارند.

| مشخصه | مقدار ثبت‌شده |
| --- | --- |
| وضعیت | `completed`؛ بدون توقف زودهنگام |
| محیط، seed آموزش و دستگاه | `HalfCheetah-v5`، `1`، `cuda` |
| تعامل با محیط | `500,000` گام، شامل `25,000` گام warmup |
| ادامه از checkpoint | انجام نشده؛ `resume_count=0` |
| بهترین میانگین بازده A | **7820.923333458641** در گام **490,000** |
| بازده نهایی A | **7460.841126247181 ± 138.43523148001213** |
| بهترین و نهایی بازده B | **7180.585995899632 ± 688.5897862693917** در گام **500,000** |
| تعداد به‌روزرسانی هر Critic | `475,000` |
| تعداد به‌روزرسانی هر Actor | `237,000` |

اعداد `±` انحراف معیار جمعیتی بازده ۱۰ اپیزود ارزیابی (`ddof=0`) هستند، نه فاصلهٔ اطمینان. بهترین A در گام 490k انحراف معیار `118.04180818751573` دارد. بهترین A و بهترین B متعلق به دو snapshot زمانی متفاوت‌اند.

| گام محیط | میانگین بازده A | میانگین بازده B |
| --- | --- | --- |
| 100,000 | 3058.38 | 2271.86 |
| 200,000 | 4847.62 | 4357.80 |
| 300,000 | 6051.70 | 5447.74 |
| 400,000 | 6699.32 | 4106.94 |
| 490,000 | 7820.92 | 6295.69 |
| 500,000 | 7460.84 | 7180.59 |

این نتیجه مربوط به **یک seed آموزش** است. seedهای ارزیابی در طول آموزش تکرار شده‌اند و برای انتخاب checkpoint به کار رفته‌اند؛ بنابراین امتیاز بهترین checkpoint، ارزیابی نهایی روی seedهای کنارگذاشته‌شده نیست. این اجرا عملکرد خوب همین ترکیب را نشان می‌دهد، اما سهم علّی هر جزء بدون ablation جداگانه تعیین نشده است.

## ۲. چهار شبکه و معنای دقیق نام‌ها

برای هر شاخهٔ $i\in\{A,B\}$، Actor را $\mu_{\theta_i}$، Critic را $Q_{\phi_i}$ و بافر را $D_i$ می‌نامیم.

| نماد | نام در کد | نقش |
| --- | --- | --- |
| $\mu_{\theta_A}$ | `actor` | سیاست قطعی A |
| $Q_{\phi_A}$ | `critic` | تخمین مقدار اقدام با ادامهٔ سیاست A |
| $\mu_{\theta_B}$ | `target_actor` | سیاست قطعی B؛ مستقلاً با Adam آموزش می‌بیند |
| $Q_{\phi_B}$ | `target_critic` | تخمین مقدار اقدام با ادامهٔ سیاست B؛ مستقلاً با Adam آموزش می‌بیند |

واژهٔ `target` در نام دو شبکهٔ دوم تاریخی است. هر چهار شبکه پارامترهای مستقل دارند و از ابتدا مستقل مقداردهی می‌شوند. تعداد شبکه‌های trainable چهار و تعداد کپی‌های frozen target صفر است. به‌روزرسانی Polyak وجود ندارد. هر شاخه فقط با Q خودش یاد می‌گیرد؛ فرمول‌ها شامل cross-bootstrap یا minimum بین دو Critic نیستند.

Actor یک MLP با دو لایهٔ پنهان `256,256` و ReLU است. خروجی خطی آن را $z_{\theta_i}(s)$ می‌نامیم. برای حدود اقدام $a_{\min},a_{\max}$:

$$
c=\frac{a_{\max}-a_{\min}}{2},\qquad b=\frac{a_{\max}+a_{\min}}{2},
$$

$$
\boxed{\mu_{\theta_i}(s)=b+c\odot\tanh z_{\theta_i}(s).}
$$

Critic ورودی الحاق‌شدهٔ $[s,a]$ را به MLP با دو لایهٔ پنهان `256,256` و ReLU می‌دهد و یک خروجی خطی اسکالر تولید می‌کند. Actor قطعی است و سر `log_std` ندارد. مشاهده و پاداش مستقیماً از محیط گرفته می‌شوند؛ در این مسیر wrapper نرمال‌سازی یا reward scaling اضافه نشده است.

## ۳. جمع‌آوری داده و دو Replay مستقل

۲۵هزار اقدام نخست به‌صورت یکنواخت از حدود مجاز اقدام انتخاب می‌شوند. هر انتقال warmup با یک قرعهٔ مستقل و احتمال برابر فقط به یکی از $D_A,D_B$ می‌رود.

پس از warmup، در **هر گام** شاخهٔ تولیدکننده با احتمال برابر انتخاب می‌شود:

$$
I_t\sim\operatorname{Uniform}\{A,B\},\qquad \epsilon_t\sim\mathcal N(0,I),
$$

$$
\boxed{a_t=\operatorname{clip}_{[a_{\min},a_{\max}]}
\left(\mu_{\theta_{I_t}}(s_t)+0.2\,c\odot\epsilon_t\right).}
$$

انتقال فقط در بافر Actor تولیدکننده ثبت می‌شود؛ داده به هر دو بافر کپی نمی‌شود. انتخاب شاخه در سطح گام است، نه اپیزود. هر شاخه از یک مسیر محیطی مشترک داده می‌گیرد؛ وضعیت فعلی ممکن است حاصل اقدامات قبلی شاخهٔ دیگر باشد. داده‌ها به‌علت نویز، ترکیب سیاست‌ها و قدیمی‌شدن سیاست رفتار، off-policy هستند.

ظرفیت کل Replay یک میلیون و ظرفیت هر بافر ۵۰۰هزار است. هر دور آموزش، از هر بافر مستقلاً یک minibatch با $N=256$ و **با جایگذاری** نمونه‌برداری می‌شود. انتقال تکراری در محاسبهٔ میانگین loss تکرار می‌شود، ولی حافظهٔ آن فقط یک بار refresh می‌شود.

شمارش نهایی: `25,000` انتقال warmup، `238,027` انتقال از A و `236,973` انتقال از B؛ سهم B پس از warmup برابر `0.4988905263` است. اندازهٔ نهایی بافرها با احتساب warmup: A برابر `250,431` و B برابر `249,569`.

## ۴. حافظهٔ مقدار: مقدار ذخیره‌شده دقیقاً چیست؟

هر انتقال $k$ در بافر شاخهٔ $i$ اطلاعات زیر را نگه می‌دارد:

$$
(s_k,a_k,r_k,s'_k,\mathrm{terminated}_k,\mathrm{truncated}_k,v_k,u_k).
$$

$v_k$ تخمین ذخیره‌شدهٔ **مقدار وضعیت بعدی تحت سیاست همان شاخه** است؛ خودِ target کامل یا مقدار $Q(s_k,a_k)$ نیست. $u_k$ شمارهٔ آخرین دور refresh حافظه است. این دو دادهٔ Replay هستند، پارامتر شبکه یا متغیر دارای optimizer نیستند. پیاده‌سازی برای تشخیص بازنویسی خانه‌های بافر، generation tag هم نگه می‌دارد.

اگر $u$ تعداد دورهای آموزش کامل‌شده تا این لحظه باشد، هنگام درج انتقال و **پیش از آموزش آن گام**:

$$
m_k=1-\mathbf1[\mathrm{terminated}_k],
$$

$$
v_k\leftarrow
\begin{cases}
0,&m_k=0,\\
\operatorname{sg}\!\left[Q_{\phi_i}(s'_k,\mu_{\theta_i}(s'_k))\right],&m_k=1,
\end{cases}
\qquad u_k\leftarrow u.
$$

$\operatorname{sg}$ یعنی stop-gradient. پایان واقعی محیط bootstrap را قطع می‌کند؛ پایان ناشی از محدودیت زمان (`truncated`) آن را قطع نمی‌کند. مرجع انتقال جدید از شبکه‌های همان لحظه به دست می‌آید؛ همهٔ مراجع از صفر شروع نمی‌شوند.

## ۵. دو loss دقیق Critic و مسیر گرادیان

در دور بعدی، برای minibatch شاخهٔ $i$، **نسخهٔ قدیمی حافظه** target را می‌سازد:

$$
\boxed{y_{i,k}=\operatorname{sg}[r_k+0.99\,m_k\,v_k].}
$$

دو loss جداگانه عبارت‌اند از:

$$
\boxed{L_{Q_A}=\frac{1}{2N}\sum_{k\in B_A}
\left[Q_{\phi_A}(s_k,a_k)-y_{A,k}\right]^2,}
$$

$$
\boxed{L_{Q_B}=\frac{1}{2N}\sum_{k\in B_B}
\left[Q_{\phi_B}(s_k,a_k)-y_{B,k}\right]^2.}
$$

اقدام $a_k$ همان اقدام واقعاً اجراشده و ذخیره‌شده، شامل اثر نویز جمع‌آوری، است. گرادیان هر loss فقط به Critic همان شاخه می‌رسد:

$$
\nabla_{\phi_i}L_{Q_i}=\frac1N\sum_{k\in B_i}
\left[Q_{\phi_i}(s_k,a_k)-y_{i,k}\right]
\nabla_{\phi_i}Q_{\phi_i}(s_k,a_k).
$$

از داخل target به Actor، Critic یا حافظه گرادیانی عبور نمی‌کند. این به‌روزرسانی semi-gradient است؛ مشتق‌گیری full Bellman-residual از دو طرف معادله انجام نمی‌شود.

## ۶. دو loss دقیق Actor

Actor روی **وضعیت فعلی Replay یعنی $s_k$** آموزش می‌بیند. اگر $d$ تعداد ابعاد اقدام باشد:

$$
\boxed{L_{\mu_A}=-\frac1N\sum_{k\in B_A}
Q_{\phi_A}(s_k,\mu_{\theta_A}(s_k))
+\frac{0.001}{Nd}\sum_{k\in B_A}\sum_{j=1}^{d}z_{\theta_A,j}(s_k)^2,}
$$

$$
\boxed{L_{\mu_B}=-\frac1N\sum_{k\in B_B}
Q_{\phi_B}(s_k,\mu_{\theta_B}(s_k))
+\frac{0.001}{Nd}\sum_{k\in B_B}\sum_{j=1}^{d}z_{\theta_B,j}(s_k)^2.}
$$

در ساخت گراف Actor، وزن‌های Critic ثابت‌اند ولی مشتق Q نسبت به اقدام زنده می‌ماند:

$$
\nabla_{\theta_i}L_{\mu_i}
=-\frac1N\sum_k
\left.\nabla_a Q_{\phi_i}(s_k,a)\right|_{a=\mu_{\theta_i}(s_k)}
\nabla_{\theta_i}\mu_{\theta_i}(s_k)
+\frac{2(0.001)}{Nd}\sum_{k,j}
z_{\theta_i,j}(s_k)\nabla_{\theta_i}z_{\theta_i,j}(s_k).
$$

جملهٔ دوم جریمهٔ مربع **خروجی پیش از tanh** است. این جمله logitهای بسیار بزرگ را به سمت صفر می‌کشد و حتی وقتی مشتق tanh عددی صفر شده باشد مسیر گرادیان مستقل دارد. این جریمه ممکن است سیاست را از اقدامات نزدیک مرز دور کند و بخشی از هدف واقعی آموزش است. entropy، دمای قابل‌آموزش، جریمهٔ اختلاف دو Actor یا min-Q در loss Actor وجود ندارد. هنگام محاسبهٔ این loss نویز اکتشاف اضافه نمی‌شود.

| loss | پارامترهایی که گرادیان می‌گیرند |
| --- | --- |
| $L_{Q_A}$ | فقط $\phi_A$ |
| $L_{Q_B}$ | فقط $\phi_B$ |
| $L_{\mu_A}$ | فقط $\theta_A$؛ مشتق نسبت به اقدام از $Q_A$ عبور می‌کند |
| $L_{\mu_B}$ | فقط $\theta_B$؛ مشتق نسبت به اقدام از $Q_B$ عبور می‌کند |

## ۷. پیشنهاد refresh حافظه و زمان commit

پیش از **هر optimizer step**، با همان شبکه‌هایی که lossها را ساخته‌اند، پیشنهاد refresh برای انتقال‌های نمونه‌برداری‌شده محاسبه می‌شود:

$$
\ell_{i,k}=\operatorname{sg}\!\left[Q_{\phi_i}(s'_k,\mu_{\theta_i}(s'_k))\right],
$$

$$
\Delta u_k=u+1-u_k,\qquad
\rho_k=\min\left(0.25,\;1-\exp\left[-\frac{\Delta u_k}{200}\right]\right),
$$

$$
\boxed{v^{\mathrm{proposal}}_k=
\begin{cases}
0,&m_k=0,\\
v_k+\rho_k(\ell_{i,k}-v_k),&m_k=1.
\end{cases}}
$$

زمان با **دور به‌روزرسانی learner** سنجیده می‌شود، نه تعداد اپیزود یا صرفاً تعداد دفعات نمونه‌شدن انتقال. برای مرجعی که همین دور قبلی refresh شده، $\rho\approx0.00498752$ است. سقف `0.25` مانع می‌شود یک انتقال بسیار قدیمی فوراً کل مقدار زنده را جایگزین کند.

بعد از موفقیت optimizerها و محدودسازی گام Actor، برای هر Critic که واقعاً به‌روزرسانی شده است:

$$
v_k\leftarrow v^{\mathrm{proposal}}_k,\qquad u_k\leftarrow u+1.
$$

در نتیجه، target این دور از $v_k$ قدیمی و **نه** از پیشنهاد جدید یا Q پس از optimizer استفاده می‌کند. تنها انتقال‌های نمونه‌شده refresh می‌شوند. اندیس تکراری یک بار commit می‌شود؛ batch دارای خانهٔ بازنویسی‌شده یا timestamp قدیمی رد می‌شود. نمونه‌گیری تشخیصی RNG مستقل دارد و حافظه را commit نمی‌کند.

## ۸. Adam، clipping و محدودسازی تغییر اقدام

چهار Adam مستقل استفاده می‌شود. نرخ یادگیری هر Critic برابر `3e-4` و هر Actor برابر `1e-4` است. برای همه: `betas=(0.9,0.999)`، `eps=1e-8`، `weight_decay=0` و `amsgrad=False`.

تمام گرادیان‌های لازم، با پارامترهای **پیش از هر چهار step** محاسبه می‌شوند. پس از بررسی finite بودن lossها، پیشنهاد حافظه و گرادیان‌های خام و norm آن‌ها، norm سراسری گرادیان هر شبکهٔ انتخاب‌شده با `clip_grad_norm_(..., 10.0)` محدود می‌شود. گرادیان‌های clip‌شده نیز بررسی می‌شوند. loss یا گرادیان نامتناهی/NaN باعث رد دور، بدون optimizer step و بدون commit حافظه می‌شود. norm ثبت‌شده در metrics پس از clipping است.

برای Actor، $\theta_i^{old}$ را پارامتر پیش از Adam و $\Delta\theta_i^{Adam}$ را جابه‌جایی پیشنهادی Adam بگیرید. سپس:

$$
\theta_i^{candidate}=\theta_i^{old}+\alpha\Delta\theta_i^{Adam},
$$

$$
D_i(\alpha)=\sqrt{\frac1{Nd}\sum_{k,j}
\left(\frac{\mu_{\theta_i^{candidate},j}(s_k)
-\mu_{\theta_i^{old},j}(s_k)}{c_j}\right)^2}.
$$

بزرگ‌ترین ضریب پذیرفته‌شده به‌ترتیب آزمون از مجموعهٔ زیر انتخاب می‌شود:

$$
\alpha\in\{1,2^{-1},2^{-2},\ldots,2^{-11},0\},
\qquad \boxed{D_i(\alpha)\le0.02.}
$$

اگر هیچ گام غیرصفر پذیرفته نشود، پارامترهای قدیمی برمی‌گردند. این کنترل، RMS تغییر اقدام **روی همان minibatch و با تقسیم بر action scale** است؛ تضمین نقطه‌ای برای تمام وضعیت‌ها، محدودیت norm پارامتر یا آزمون افزایش بازده نیست. momentها و شمارندهٔ Adam پس از کوچک‌کردن گام پارامتر rollback نمی‌شوند. تانسورهای موقت پارامتر، شبکهٔ target دائمی جدید ایجاد نمی‌کنند.

## ۹. زمان‌بندی و شبه‌کد مطابق اجرا

پس از درج انتقال گام 25,001، در صورت آماده‌بودن هر دو بافر، دور اول آموزش انجام می‌شود. در این اجرا هر دو بافر آماده بودند. هر گام پس از warmup دقیقاً یک دور آموزش دارد؛ هر دور هر دو Critic را به‌روزرسانی می‌کند. در اولین ۱۰۰۰ دور، هر دو Actor ثابت می‌مانند. پس از آن Actorها فقط در دورهای زوج به‌روزرسانی می‌شوند؛ اولین گام Actor در دور `1002`، متناظر با گام محیط `26,002` است.

```text
initialize independent mu_A, Q_A, mu_B, Q_B and four Adam optimizers
initialize separate replay D_A, D_B; completed_update_rounds u = 0
reset training environment with seed 1
select action for environment step 1

for t = 1 ... 500000:
    execute previously selected action; observe s_next, r, terminated, truncated
    choose destination replay from action producer
        (for uniform warmup: independently assign A or B with probability 0.5)
    initialize stored next-state reference with destination's own Q and mu
    insert transition, reference and timestamp u into that replay
    reset environment if terminated or truncated

    select action for step t+1 using networks BEFORE this step's learning
        if t+1 <= 25000: uniform action
        else: choose A/B with probability 0.5; own deterministic mu + noise

    if t > 25000 and both replay sizes >= 256:
        q = u + 1
        sample B_A and B_B independently, with replacement
        validate sampled generations and reference timestamps
        compute reference proposals using PRE-UPDATE networks
        build both Q losses from OLD stored references
        build both actor losses on CURRENT replay states
        actors_due = (q > 1000) and (q % 2 == 0)
        compute both Q gradients and, when due, both actor gradients
        check raw finiteness; clip each due network's gradient norm to 10
        reject non-finite values before any optimizer step
        step Adam in order: Q_A, Q_B, mu_A if due, mu_B if due
        limit each due actor's parameter displacement by action RMS <= 0.02
        u = q
        commit PRECOMPUTED reference proposals for updated critics

    if t % 10000 == 0 or t == 500000:
        evaluate A and B separately, deterministically, without collection noise
        update the best checkpoint for each actor separately
```

انتخاب اقدام بعدی قبل از آموزش گام فعلی، جزئیات واقعی trainer است و برای بازتولید دقیق مسیر نمونه‌ها اهمیت دارد. ارزیابی اولیه در گام صفر نیز انجام شده است.

## ۱۰. تنظیمات و seedهای لازم برای بازتولید

| تنظیم | مقدار |
| --- | --- |
| `algorithm_variant` | `four_network_value_memory_ddpg_v1` |
| `q_objective` | `own_policy_replay_value_memory_v1` |
| `actor_objective` | `deterministic_own_q_logit_regularized_v1` |
| discount | `0.99` |
| شبکه‌ها | دو لایهٔ پنهان `256,256`، ReLU، `pytorch_default` |
| minibatch هر شاخه | `256` |
| ظرفیت Replay هر شاخه / کل | `500000 / 1000000` |
| warmup / کل تعامل | `25000 / 500000` |
| LR هر Actor / هر Critic | `0.0001 / 0.0003` |
| فرکانس Critic / Actor | هر دور / هر ۲ دور، پس از ۱۰۰۰ دور critic-only |
| جریمهٔ logit / سقف تغییر RMS اقدام | `0.001 / 0.02` |
| ثابت زمانی حافظه / سقف mix | `200.0 / 0.25` |
| std نویز جمع‌آوری در واحد نرمال اقدام | `0.2` |
| سقف norm گرادیان هر شبکه | `10.0` |
| bootstrap روی truncation | `true` |
| توقف صرفاً به‌علت saturation | غیرفعال؛ threshold برابر `null` |
| `torch_deterministic / cudnn_benchmark` | `true / false` |
| ارزیابی / metrics / تشخیص پایداری | هر `10000 / 500 / 5000` گام محیط |

| کاربرد RNG | seed |
| --- | --- |
| آموزش، reset اولیه و اقدامات یکنواخت warmup | `1` |
| مقداردهی اولیه Actor A | `1001` |
| مقداردهی اولیه Critic A | `2001` |
| مقداردهی اولیه Critic B | `3001` |
| مقداردهی اولیه Actor B | `4001` |
| seed پایهٔ sampling برای A / B | `5001 / 6001` |
| نویز collection برای A / B؛ پایه + ۱ | `5002 / 6002` |
| انتخاب تولیدکنندهٔ اقدام | `7001` |
| sampling آموزشی Replay A / B | `8001 / 9001` |
| تخصیص انتقال warmup به Replay | `10001` |
| ۱۰ seed ارزیابی هر Actor | `101,202,303,404,505,606,707,808,909,1010` |

seedهای پایهٔ sampling و پارامترهای std سیاست تصادفی در config مشترک وجود دارند، ولی Actor این نسخه قطعی است. پارامتر فعال نویز جمع‌آوری `deterministic_exploration_std=0.2` است؛ مقدار صفر `exploration_noise.std_fraction_of_action_scale` آن را غیرفعال نمی‌کند. `actor_initial_std`، حدود `actor_log_std`، تنظیمات `entropy_*` و `soft_target_tau=0.005` در این روش وارد معادلات نمی‌شوند.

خروجی ذخیره‌شدهٔ سلول setup نوت‌بوک، محیط `new-three-network-ddpg-gpu`، نسخهٔ `Torch 2.7.1+cu118` و `CUDA: True` را ثبت کرده است. تکرار seedها به‌تنهایی تضمین برابری بیت‌به‌بیت بین دستگاه‌ها و نسخه‌های runtime نیست.

## ۱۱. ارزیابی، checkpoint و اجرای مجدد

ارزیابی هر Actor در محیط جداگانه و بدون نویز انجام می‌شود. امتیاز گزارش‌شده جمع **بدون discount** پاداش‌های اپیزود است:

$$
R_e=\sum_{t=0}^{T_e-1}r_t,\qquad
\bar R=\frac1{10}\sum_{e=1}^{10}R_e.
$$

در مقابل، Critic برای بازده discount‌شده با $\gamma=0.99$ آموزش می‌بیند. بنابراین Q حدود ۵۰۰ و بازده اپیزود حدود ۷۵۰۰ واحد یکسانی از نظر افق جمع‌زدن ندارند و نباید مستقیماً برابر فرض شوند. این اجرا به‌تنهایی کالیبراسیون Q در برابر Monte Carlo را ثابت نمی‌کند.

| فایل داخل `RUN/checkpoints` | کاربرد |
| --- | --- |
| `best.pt` | snapshot کامل دو جفت شبکه در گام 490k، انتخاب‌شده با امتیاز A |
| `best_target_actor.pt` | snapshot کامل دو جفت شبکه در گام 500k، انتخاب‌شده با امتیاز B |
| `last.pt` | وضعیت نهایی گام 500k، شامل اطلاعات ادامهٔ آموزش |

checkpointها وزن‌ها، وضعیت optimizerها، بافرها، حافظه‌های مقدار، timestampها، generationها و RNGها را ذخیره می‌کنند. وضعیت داخلی شبیه‌ساز ذخیره نمی‌شود؛ ادامهٔ صریح آموزش محیط را reset می‌کند. اجرای موفق حاضر fresh بوده و از SAC یا اجرای قبلی resume نشده است.

برای تکرار، از [نوت‌بوک همین روش](../notebooks/four_network_value_memory_ddpg.ipynb) و [preset متناظر](../configs/four_network/halfcheetah_value_memory_ddpg.json) با kernel تازه و نام آزمایش جدید استفاده کنید و مقادیر مؤثر را با `RUN/config.json` تطبیق دهید. نسخهٔ منتشرشدهٔ نوت‌بوک خروجی پاک‌شده و `RUN_TRAINING=False` دارد؛ نسخهٔ اجراشده در آرشیو محلی نگه‌داری شده است. این مستندسازی آموزش تازه‌ای اجرا نکرده است.

## ۱۲. تفسیر فنی نتیجه و محل معادلات در کد

ترکیب اجراشده، سه مهار عددی/آموزشی مشخص دارد: target از حافظهٔ قبلی می‌آید و refresh آن کند است؛ Actor با تأخیر و LR کمتر از Critic آموزش می‌بیند؛ جریمهٔ logit و سقف تغییر اقدام، حرکت سیاست را کنترل می‌کنند. هر Critic و Actor نیز از هدف همان سیاست استفاده می‌کنند. این‌ها سازوکارهای پیاده‌سازی‌شده‌اند؛ اینکه کدام‌یک چه مقدار از رشد بازده را ایجاد کرده، از یک اجرای ترکیبی قابل استخراج نیست.

در آخرین minibatch، میانگین Qهای A/B حدود `500.37 / 507.98`، RMS تغییر اقدام Actorها `0.01210 / 0.01342` و ضریب پذیرفته‌شدهٔ گام هر دو `1.0` بوده است. سهم مؤلفه‌های اقدام با $|\tanh(z)|>0.95$ حدود `0.589 / 0.594` است. این اعداد آمار minibatch هستند؛ saturation بالا در کنار بازده خوب نشان می‌دهد saturation به‌تنهایی معیار شکست نیست. هیچ‌یک از این آمار، تضمین همگرایی یا اثبات برتری بر الگوریتم‌های دیگر نیست.

| مرجع محلی | بخش قابل بررسی |
| --- | --- |
| [value_memory_ddpg.py](../src/four_network_actor_critic/value_memory_ddpg.py) | `initial_reference`، `compute_losses`، `memory_proposal`، `_limit_policy_step`، `update` |
| [value_memory_replay.py](../src/four_network_actor_critic/value_memory_replay.py) | ذخیره، sampling، اعتبارسنجی و commit یک‌بارهٔ حافظه |
| [algorithm.py](../src/four_network_actor_critic/algorithm.py) | چهار Adam، RNG نویز، محاسبهٔ همهٔ گرادیان‌ها قبل از step، clipping |
| [trainer.py](../src/four_network_actor_critic/trainer.py) | ساخت شبکه‌ها، collection، دو Replay، زمان‌بندی و انتخاب checkpoint |
| [networks.py](../src/three_network_ddpg/networks.py) | معماری `Actor` و `Critic` |
| [evaluation.py](../src/three_network_ddpg/evaluation.py) | ارزیابی قطعی و محاسبهٔ mean/std |
| [یادداشت طراحی و بررسی‌های قبل از اجرا](FOUR_NETWORK_VALUE_MEMORY.md) | انگیزهٔ طراحی و آزمایش‌های محدود پیش از اجرای 500k |

این README رفتار مسیر فعلی کد را با شناسهٔ الگوریتم، config و شمارنده‌های ذخیره‌شده تطبیق می‌دهد. نسخهٔ منتشرشده فقط مسیر حافظهٔ مقدار و ابزارهای موردنیاز آن را نگه می‌دارد. checkpointها و خروجی اجرای اصلی محلی هستند و در Git قرار نمی‌گیرند؛ شناسهٔ commit جدید به‌تنهایی آرشیو runtime اجرای تاریخی نیست.
