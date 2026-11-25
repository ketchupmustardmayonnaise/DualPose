# T37 raw-data 펌웨어 패치 가이드

처음 하는 사람이 순서대로 따라 할 수 있도록 쓴 문서입니다. 끝까지 따라 하면
maXTouch 터치 패널의 정전용량 raw 데이터가 USB로 흘러나오고, PC에서 히트맵으로
볼 수 있습니다.

설계 배경과 각 수정의 이유는 [INTEGRATION.md](INTEGRATION.md)에 있습니다.
이 문서는 "무엇을 어떤 순서로 누르는가"만 다룹니다.

---

## 0. 준비물

| 항목 | 버전 / 위치 |
|---|---|
| MPLAB X IDE | v6.35 |
| XC32 컴파일러 | v5.10 |
| Device Family Pack | PIC32MZ-EF_DFP (설치된 아무 버전, 예: 1.6.179) |
| 베이스 프로젝트 | Microchip `gfx_apps_pic32mz_ef` |
| 보드 | PIC32MZ EF Curiosity 2.0 + mXT336T 터치 디스플레이 |
| 호스트 | Python 3 + `pyserial`, `numpy`, `matplotlib` |

베이스 프로젝트는 Microchip이 배포하는 그래픽 예제 모음입니다. 이 저장소에는
**패치 조각만** 들어 있고 전체 펌웨어는 없습니다. 먼저 베이스 프로젝트를 받아
두세요.

USB 케이블은 보드의 **DEBUG USB**에 꽂습니다. TARGET USB는 PIC32 자체의 USB
주변장치라 프로그래밍과 무관합니다.

---

## 1. 프로젝트 열기

### 1-1. 어떤 `.X` 폴더인가

`apps/legato_quickstart/firmware` 아래에 `.X` 폴더가 여러 개 있습니다. 쓸 것은
하나뿐입니다:

```
legato_qs_mzef_cu2_cpro_parallel.X
```

MPLAB X에서 *File → Open Project* 로 이 폴더를 엽니다.

구성(configuration)은 `ili9488_rgb565_mxt_mzef_cu_cpro` 입니다. 아래에서
`<CONFIG>` 라고 쓰면 전부 이 이름을 가리킵니다.

### 1-2. DFP 고르기

프로젝트가 고정해 둔 DFP 버전(1.3.58)이 설치되어 있지 않으면 빌드가 이렇게
실패합니다:

```
pic32m-gcc.exe: error: No DFP location has been provided.
The -mdfp option is required when using -mprocessor.
```

Projects 창에서 구성 노드를 우클릭 → *Properties* → 왼쪽 트리의 **Packs**
목록에서 **설치되어 있는 버전**을 고르고 Apply 합니다.

> "Omit pack options"(= *Override default device support*)는 건드리지 마세요.
> 기본값 **Do not override** 가 맞습니다. 이 값이어야 MPLAB X가 `-mdfp` 를
> 붙여 줍니다. "Compiler location" 으로 바꾸면 XC32 v5.10에는 팩이 없어서
> 오히려 더 나빠집니다.

### 1-3. 빈 상태로 한 번 빌드

*Clean and Build* 가 성공하는지 먼저 확인하세요. 여기서 실패하면 패치 문제가
아니라 환경 문제이므로, 패치하기 전에 해결해야 합니다.

---

## 2. MCC 설정  ⚠️ 반드시 패치보다 먼저

> **순서를 지켜야 합니다.** MCC의 *Generate* 는 `src/config/<CONFIG>/` 아래를
> 통째로 다시 만듭니다. `drv_maxtouch.c` / `drv_maxtouch.h` 가 바로 그 아래에
> 있어서, 패치한 뒤에 Generate 하면 **삽입한 코드가 전부 사라집니다.**
> MCC 작업을 먼저 끝내고, Generate를 마친 다음에 3장으로 넘어가세요.

*Tools → Embedded → MPLAB Code Configurator* 를 엽니다.

### 2-1. UART6 추가

베이스 프로젝트에는 UART6가 없습니다. 없는 채로 패치하면 링크 단계에서
`UART6_SerialSetup`, `UART6_Write` 등을 찾지 못해 실패합니다.

*Device Resources* 에서 **UART6** 를 찾아 프로젝트에 추가합니다.

### 2-2. 핀 배정

*Pin Configuration* 에서:

| 핀 번호 | 기능 | 포트 |
|---|---|---|
| 57 | `U6RX` | RF13 |
| 79 | `U6TX` | RF2 |

### 2-3. I2C 속도

I2C2 설정에서 **I2C Baud Rate (Hz)** 에 `200000` 을 넣습니다.

> 이 칸은 **Hz 단위**입니다. 레지스터 값 `242` 를 직접 넣는 칸이 아닙니다.
> `200000` 을 넣으면 MCC가 `I2C2BRG = 242` 를 계산해서 생성합니다.
>
> 기본값인 10 kHz로 두면 T37 한 프레임 읽는 데 ~700 ms가 걸려서 쓸 수 없습니다.

### 2-4. Generate

*Generate* 를 누릅니다. 끝나면 아래 값이 실제로 들어갔는지 확인하세요:

| 파일 | 기대값 |
|---|---|
| `src/config/<CONFIG>/peripheral/gpio/plib_gpio.c` | `U6RXR = 9;` |
| `src/config/<CONFIG>/peripheral/gpio/plib_gpio.c` | `RPF2R = 4;` |
| `src/config/<CONFIG>/peripheral/i2c/master/plib_i2c2_master.c` | `I2C2BRG = 242;` |

> `plib_gpio.c` 를 손으로 고치지 마세요. 위 두 줄은 MCC가 만들어 줍니다.
>
> 혹시 다른 문서에서 "`RPB3R = 7` 을 넣어 UART6 TX를 RPB3로 뺀다"는 설명을
> 보셨다면 그건 틀린 내용입니다. RB3는 PPS 출력 그룹 2에 속하는데 U6TX는 그룹
> 3/4에만 존재하고, 그룹 2에서 값 7은 `SDO3` 입니다. 즉 그 줄은 이 프로젝트가
> 추가하는 게 아니라 원래 있던 SPI3 설정이고, RPB3에 선을 연결해도 UART
> 데이터는 나오지 않습니다.

---

## 3. 파일 4개 패치

패치할 파일과 가져올 원본:

| 번호 | 고칠 파일 (베이스 프로젝트) | 가져올 파일 (이 저장소) | 방식 |
|---|---|---|---|
| ① | `firmware/src/app.c` | `firmware/app.c` | 통째로 교체 |
| ② | `firmware/src/app.h` | `firmware/app.h` | 통째로 교체 |
| ③ | `firmware/src/config/<CONFIG>/driver/input/drv_maxtouch.c` | `firmware/driver/drv_maxtouch_t37.c` | 중간에 삽입 |
| ④ | `firmware/src/config/<CONFIG>/driver/input/drv_maxtouch.h` | `firmware/driver/drv_maxtouch_t37.h` | 중간에 삽입 |

시작 전에 원본 4개를 복사해서 백업해 두세요. ③④는 Generate 때 어차피
덮어써지지만, ①② 는 직접 쓴 코드가 들어가는 곳이라 백업이 의미가 있습니다.

### ① `src/app.c` — 통째로 교체

이 저장소의 `firmware/app.c` 내용으로 전체를 덮어씁니다. 원본에 남길 내용은
없습니다.

### ② `src/app.h` — 통째로 교체

마찬가지로 `firmware/app.h` 내용으로 전체를 덮어씁니다.

### ③ `drv_maxtouch.c` — 삽입

`mxt_obj_instances()` 함수가 끝나는 곳과 `#define dev_dbg` 사이에 넣습니다.
원본에서 이 부분을 찾으세요:

```c
size_t mxt_obj_instances(const struct mxt_object *obj)
{
	return obj->instances_minus_one + 1;
}
                              /* <-- 여기에 삽입 */
#define dev_dbg(dev, format, ...)		     \
```

`firmware/driver/drv_maxtouch_t37.c` 의 **전체 내용**을 그 자리에 붙여넣습니다.

> ⚠️ **가장 흔한 실수: `#define` 블록을 빠뜨리는 것.**
>
> 파일 중간쯤에 이런 줄들이 있습니다:
>
> ```c
> #define MXT_T8_TCHDRIFT         2
> #define MXT_T8_DRIFTST          3
> #define MXT_T8_TCHAUTOCAL       4
> #define MXT_T8_ATCHCALST        6
> #define MXT_T8_ATCHCALSTHR      7
> #define MXT_T8_ATCHFRCCALTHR    8
> #define MXT_T8_ATCHFRCCALRATIO  9
> ```
>
> 함수만 복사하고 이 `#define` 들을 놓치면 빌드가 이렇게 실패합니다:
>
> ```
> error: 'MXT_T8_TCHDRIFT' undeclared (first use in this function)
> ```
>
> 파일 맨 위 주석부터 맨 아래 `}` 까지 **전부** 복사하세요.

### ④ `drv_maxtouch.h` — 삽입

`DRV_MAXTOUCH_Close` 선언 다음, `#ifdef __cplusplus` 앞에 넣습니다:

```c
void DRV_MAXTOUCH_Close ( DRV_HANDLE handle );
                              /* <-- 여기에 삽입 */
#ifdef __cplusplus
    }
#endif
```

`firmware/driver/drv_maxtouch_t37.h` 에서 **가운데 부분만** 가져옵니다.
`#define DRV_MAXTOUCH_T37_MODE_DELTAS` 줄부터 마지막 함수 선언까지입니다.

이 네 줄은 **가져오지 마세요** — 이미 `drv_maxtouch.h` 안에 있거나 충돌합니다:

```c
#ifndef DRV_MAXTOUCH_T37_H
#define DRV_MAXTOUCH_T37_H
#include "driver.h"
#endif /* DRV_MAXTOUCH_T37_H */
```

---

## 4. 빌드

*Clean and Build* 합니다.

이 프로젝트는 `-Werror -Wall` 로 컴파일하므로 **경고 하나만 나도 빌드가
실패합니다.** 붙여넣다가 줄이 잘리거나 중괄호가 어긋나지 않았는지 확인하세요.

---

## 5. 보드에 굽기

**Debug Project(🐞)가 아니라 Run Project(▶)** 를 쓰세요. 디버그 세션으로 올리면
세션이 끝날 때 CPU가 정지 상태로 남아서, 포트는 열리는데 데이터가 안 나옵니다.

처음 Run 할 때 툴 선택 창이 뜹니다. 목록에 `MPLAB® PKoB4 In-Circuit Debugger`
와 시리얼 번호(`BUR...`)가 보이면 정상입니다.

> 목록이 비어 있거나 `SN:None` 으로 뜨고, 장치 관리자에
> `MPLAB® PKoB4 In-Circuit Debugger - **Bootloader**` 로 보인다면 디버거가
> 부트로더 모드에 갇힌 것입니다. USB를 뺐다 꽂고, 그래도 안 되면
> *Tools → Hardware Tool Emergency Boot Firmware Recovery* 를 실행하세요.

**패널 위에 아무것도 올리지 않은 상태로** 전원이 들어가야 합니다. 부팅 순간의
상태가 그 세션 전체의 기준점이 됩니다. 손이 올라간 채로 부팅하면 그게 "비어
있는 상태"로 기억되어, 손을 치웠을 때 음수 이미지가 계속 찍힙니다.

---

## 6. 호스트에서 확인

별도의 USB-시리얼 어댑터는 필요 없습니다. PKoB4가 가상 COM 포트를 만들어
주므로 DEBUG USB 케이블 하나로 데이터까지 들어옵니다.

### 6-1. COM 포트 번호 찾기

```powershell
Get-CimInstance Win32_SerialPort | ForEach-Object { "{0}  SN={1}" -f $_.DeviceID, ((Get-PnpDeviceProperty -InstanceId $_.PNPDeviceID -KeyName DEVPKEY_Device_Parent).Data -split '\\')[-1] }
```

출력의 `SN=BUR...` 이 툴 선택 창에 뜨는 시리얼과 같습니다. 보드가 여러 대일 때
어느 포트가 어느 보드인지 이걸로 구분합니다.

### 6-2. 라이브 히트맵

```powershell
python <저장소>\host\t37_reader.py --port COM6 --baud 115200 --plot
```

`14 x 8` 격자가 뜨고 손을 대면 값이 변하면 성공입니다.

### 6-3. 데이터 저장

```powershell
python <저장소>\host\t37_reader.py --port COM6 --baud 115200 --csv capture.csv --label open_hand
```

---

## 7. 알려진 제약 — 보드레이트

펌웨어는 460800을 요청하지만 **실제로는 115200이 나옵니다.** 그래서 위 명령들에
`--baud 115200` 이 붙어 있습니다.

원인은 MCC가 만드는 `plib_uart6.c` 입니다:

```c
/* UART6_Initialize() */
U6MODE = 0x0;        /* BRGH 비트가 0 */

/* UART6_SerialSetup() */
bool brgh = 1;                                            /* 1이라고 가정하고 */
uxbrg = (((srcClkFreq >> 2) + (baud >> 1)) / baud) - 1;   /* BRGH=1 공식으로 계산 */
/* 그런데 U6MODE의 BRGH 비트는 끝내 쓰지 않음 */
```

460800을 요청하면 `U6BRG = 53` 이 되는데, BRGH=0이므로 실제 속도는
`100e6 / (16 × 54) ≈ 115740` — 정확히 1/4입니다.

고치려면 `plib_uart6.c` 의 `U6MODE = 0x0;` 을 다음으로 바꾸세요:

```c
U6MODE = _U6MODE_BRGH_MASK;
```

그러면 진짜 460800이 나오고 호스트에서 `--baud 460800` 을 쓰면 됩니다.
(이 파일도 MCC가 생성하므로 Generate 하면 되돌아갑니다.)

고치지 않아도 동작에는 지장이 없고, 프레임 속도만 ~17 Hz 대신 ~13-14 Hz로
제한됩니다.

---

## 8. 보드 두 대 쓰기

두 번째 보드도 같은 설정이 필요하지만, **처음부터 다시 할 필요는 없습니다.**
첫 번째 보드에서 빌드한 결과물을 두 번째 보드에 그대로 프로그래밍하면 됩니다.
툴 선택 창에서 두 번째 보드의 시리얼을 고르세요.

두 대가 연결되면 COM 포트가 두 개 나타납니다. 둘 다 넘기면 동시 캡처 모드로
들어갑니다:

```powershell
python <저장소>\host\t37_reader.py --port COM6 COM7 --baud 115200 --plot
```

두 패널의 히트맵이 한 창에 나란히 그려집니다. CSV로 받으면 `port` 열이 붙은
하나의 파일로 합쳐지고, 타임스탬프로 짝지은 `_aligned.csv` 도 같이 나옵니다.

```powershell
python <저장소>\host\t37_reader.py --port COM6 COM7 --baud 115200 --csv dual.csv --label open_hand
```

---

## 9. 문제가 생겼을 때

### `No DFP location has been provided`

DFP 버전 문제입니다. 1-2절을 보세요.

### `error: 'MXT_T8_TCHDRIFT' undeclared`

③번 패치에서 `#define MXT_T8_*` 7줄을 빠뜨렸습니다. 3장 ③의 경고를 보세요.

### `undefined reference to 'UART6_SerialSetup'`

MCC에 UART6를 추가하지 않았거나 Generate를 안 했습니다. 2-1절을 보세요.

### 패치한 코드가 사라짐

Generate를 패치보다 **나중에** 했습니다. `src/config/` 아래는 Generate 때
다시 만들어집니다. 2장 맨 위 경고를 보세요. MCC를 다시 만져야 한다면 Generate를
먼저 하고 ③④를 다시 붙여넣으세요.

### `could not open port 'COM5'`

그 번호의 포트가 없습니다. 6-1절로 실제 번호를 확인하세요.

### `PermissionError(13, '액세스가 거부되었습니다')`

다른 프로그램이 포트를 잡고 있습니다. 터미널 창이나 시리얼 모니터를 닫으세요.

### `Waiting for T37 frames...` 에서 멈춤

순서대로 확인하세요:

1. `--baud 115200` 을 썼는가 (7장)
2. Debug Project가 아니라 **Run Project** 로 올렸는가 (5장)
3. DEBUG USB를 뺐다 꽂아 전원을 다시 넣었는가
4. `I2C2BRG = 242` 가 실제로 들어갔는가 (2-4절)

### 손을 올리고 있는데 화면이 갑자기 까맣게 변함

터치 컨트롤러가 스스로 기준점을 다시 잡으면서 손을 기준점에 흡수한 것입니다.
①번 패치(`app.c`)가 이걸 막아 주므로, 증상이 나타난다면 ①이 제대로 적용되지
않았을 가능성이 큽니다.

확인 방법: 까맣게 변한 직후 손을 떼 보세요. 손 모양이 **음수로** 찍히면
재캘리브레이션이 맞습니다.

### 빌드는 되는데 패널이 인식 안 됨

`APP_STATE_T37_WAIT_READY` 에서 멈춰 있는 상태입니다. I2C 배선과
`I2C2BRG` 값을 확인하세요.
