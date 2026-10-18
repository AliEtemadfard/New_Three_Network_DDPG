# راهنمای سریع نمودارها

همه‌ی نمودارها مستقیماً از `metrics.csv` ساخته می‌شوند. محور افقی همه‌ی آن‌ها `environment_step` است و هیچ smoothing یا نرمال‌سازی روی داده‌ها انجام نمی‌شود.

نمادها:

- `mean` یعنی میانگین روی minibatch.
- $Q_c$ منتقد اصلی، $Q_t$ منتقد هدف و $\mu$ Actor است.
- $s,a,r,s'$ به‌ترتیب observation، action، reward و next observation هستند.
- $m=1-\mathrm{terminated}$ ماسک bootstrap است؛ truncation همچنان bootstrap می‌شود.
- $\operatorname{sg}[x]$ یعنی `detach` یا توقف گرادیان.
- در تنظیم فعلی: $\gamma=0.99$، $\alpha=0.01$ و $\lambda=0.1$.

## `objective_components.png`

هر عبارت در یک subplot جدا و با مقیاس خام خودش رسم می‌شود.

| خط نمودار | مقدار دقیق |
|---|---|
| `critic_td_component` | $\frac{1}{2}\operatorname{mean}[(r+m\gamma\operatorname{sg}[Q_t(s',\operatorname{sg}[\mu(s')])]-Q_c(s,a))^2]$ |
| `critic_agreement_component` | $\frac{\alpha}{2}\operatorname{mean}[(\operatorname{sg}[Q_t(s,a)]-Q_c(s,a))^2]$ |
| `target_td_component` | $\frac{1}{2}\operatorname{mean}[(r+m\gamma Q_t(s',\operatorname{sg}[\mu(s')])-\operatorname{sg}[Q_c(s,a)])^2]$ |
| `target_consistency_component` | $\frac{\lambda}{2}\operatorname{mean}[(Q_t(s',\operatorname{sg}[\mu(s')])-\operatorname{sg}[Q_c(s',\operatorname{sg}[\mu(s')])])^2]$ |

## `network_objectives.png`

| خط نمودار | مقدار دقیق |
|---|---|
| `critic_loss` | `critic_td_component + critic_agreement_component` |
| `target_critic_loss` | `target_td_component + target_consistency_component` |
| `actor_loss` | $-\operatorname{mean}[Q_c(s',\mu(s'))]$ |

Lossهای Critic و Target Critic از خروجی‌های قبل از آپدیت محاسبه می‌شوند. Actor loss بعد از آپدیت آن دو و با Critic جدید محاسبه می‌شود.

## `q_output_comparison.png`

نمودار بالا، خروجی دو منتقد روی همان نمونه‌های replay را نشان می‌دهد:

$$\overline{Q_c}=\operatorname{mean}[Q_c(s,a)]$$

$$\overline{Q_t}=\operatorname{mean}[Q_t(s,a)]$$

نمودار پایین فاصله‌ی میانگین‌ها را نشان می‌دهد:

$$|\overline{Q_c}-\overline{Q_t}|$$

این مقدار `mean(abs(Qc - Qt))` نیست؛ اختلاف‌های مثبت و منفی نمونه‌ها ممکن است همدیگر را خنثی کنند.

## `q_prime_plus_q.png`

جمع خروجی Target Critic و Critic روی state و action فعلی:

$$\operatorname{mean}[Q_t(s,a)]+\operatorname{mean}[Q_c(s,a)]$$

که دقیقاً برابر است با:

$$\operatorname{mean}[Q_t(s,a)+Q_c(s,a)]$$

## `q_prime_next_plus_q_next.png`

جمع خروجی Target Critic و Critic روی next state و همان next action:

$$\operatorname{mean}[Q_t(s',\mu(s'))]+\operatorname{mean}[Q_c(s',\mu(s'))]$$

که دقیقاً برابر است با:

$$\operatorname{mean}[Q_t(s',\mu(s'))+Q_c(s',\mu(s'))]$$

این دو نمودار نیز raw هستند و smoothing، قدرمطلق، تفریق یا تقسیم در آن‌ها انجام نمی‌شود.

## `evaluation_return.png`

برای هر evaluation seed یک episode بدون exploration noise اجرا می‌شود:

$$R_j=\sum_{k=0}^{T_j-1}r_{j,k}$$

خط اصلی:

$$\overline{R}=\frac{1}{K}\sum_{j=1}^{K}R_j$$

ناحیه‌ی سایه‌دار، میانگین به‌علاوه/منهای یک population standard deviation است:

$$\overline{R}\ \pm\ \sqrt{\frac{1}{K}\sum_{j=1}^{K}(R_j-\overline{R})^2}$$

Return بدون discount محاسبه می‌شود. در تنظیم فعلی، $K=10$ و evaluation هر ۲۵۰۰ environment step انجام می‌شود.

## `comparison_<metric>.png`

برای هر الگوریتم، خط پررنگ میانگین runها در environment stepهای دقیقاً یکسان است:

$$\overline{x}_t=\frac{1}{M_t}\sum_{j=1}^{M_t}x_{j,t}$$

اگر چند run وجود داشته باشد، خطوط کم‌رنگ runهای جداگانه و ناحیه‌ی سایه‌دار $\overline{x}_t\pm$ یک population standard deviation بین runها هستند. مقایسه‌ی پیش‌فرض روی `evaluation_return_mean` است.

## تفاوت DDPG استاندارد

در DDPG استاندارد، نمودار component فقط TD loss زیر را دارد:

$$y=r+m\gamma\operatorname{sg}[Q_{target}(s',\mu_{target}(s'))]$$

$$L_Q=\operatorname{mean}[(Q(s,a)-y)^2]$$

Actor loss آن نیز برابر است با:

$$L_\mu=-\operatorname{mean}[Q(s,\mu(s))]$$

DDPG استاندارد `target_critic_loss` ندارد، چون شبکه‌های target با Polyak update به‌روزرسانی می‌شوند و optimizer مستقل ندارند.

## به‌روزرسانی نمودارها حین Train

همه‌ی شکل‌ها در ۱۰٪، ۲۰٪، ...، ۹۰٪ آموزش بازتولید می‌شوند و همان فایل‌ها را overwrite می‌کنند. در ۱۰۰٪ نیز شکل‌های نهایی ساخته می‌شوند؛ بنابراین فایل snapshot اضافی ذخیره نمی‌شود.
