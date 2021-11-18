# 랜덤포레스트
***
## 랜덤포레스트 : [중고 불도저 가격표](https://www.kaggle.com/c/bluebook-for-bulldozers)
``` 
%load_ext autoreload
%autoreload 2
%matplotlib inline

from fastai.imports import *
from fastai.structured import *

from pandas_summary import DataFrameSummary
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from IPython.display import display

from sklearn import metrics<br>
```
<br>
데이터 과학은 소프트웨어 공학이 아닙니다. 여러분은 `PEP 8`을 따르지 않는 코드 및 `import *` 와 같은 것들 것 보게 될 것입니다. 하지만 그것은 잠깐일 뿐입니다. 우리가 지금 하고 있는 것은 모델을 프로토타이핑 하는 것이며 프로토타이핑 모델에는 어디에서도 본 적없는 남다른 모범 사례들이 있습니다. 핵심은 깊이 상호작용을 하고 반복적으로 하는 겁니다. 주피터 노트북은 이를 쉽게 만들어줍니다. 만약 `display`가 무엇인지 궁금하다면 다음 세가지 중 하나를 하십시오.<br><br>

1. 셀에 `display`를 입력하고 shift+enter 키를 누르십시오. – `<function IPython.core.display.display>`의 출처를 알 수 있습니다. <br>
2. 셀에 `?display`를 입력하고 shift+enter 키를 누르십시오. – 문서가 표시됩니다. <br>
3. 셀에 `??display`를 입력하고 shift+enter 키를 누르십시오. – 소스코드가 표시됩니다. 특히 대부분의 함수가 읽기 쉽고 5줄을 넘지 않기 때문에 fastai 라이브러리에 유용합니다.<br>
***
## 데이터 다운로드 [[12:05]](https://www.youtube.com/watch?t=12m5s&v=CzdWqFTmn0Y&feature=youtu.be)

Kaggle 대회에 참가하면 어떤 종류의 모델, 어떤 종류의 데이터에 능숙한지 알 수 있습니다. 데이터에 노이즈가 심해서 정확도가 나쁩니까? 아니면 데이터셋은 간단하지만 실수하셨습니까? 당신의 프로젝트를 진행할 때, 당신은 이런 피드백은 얻을 수 없습니다. – 우리는 그저 기준모델을 안정적으로 개발할 수 있는 효과적인 기술이 있다는 것을 알면 됩니다.<br>

머신러닝은 데이터셋을 예측할 뿐 아니라 이해할 수 있게 해주어야 합니다[[15:36]](https://www.youtube.com/watch?v=CzdWqFTmn0Y&t=936s). 그래서 익숙하지 않은 분야를 선택하면 이해할 수 있는지를 시험할 수 있습니다. 그렇지 않으면 데이터에 대한 직감으로 인해 데이터의 실제 의미를 파악하기 어려워집니다. <br><br>

여기 데이터를 다운로드하는 몇가지 방법이 있습니다.<br>
1. 컴퓨터에 다운로드하고 AWS로 `scp`하세요.
2. [[17:32]](https://www.youtube.com/watch?t=17m32s&v=CzdWqFTmn0Y&feature=youtu.be) Firefox에서 `ctrl + shift + I` 키를 눌러 웹 개발자 도구를 실행시킵니다. `Network` 탭으로 이동하여 `Download` 버튼을 클릭하고 대화상자를 빠져나갑니다. 그러면 네트워크 연결이 표시됩니다. 그 후 마우스 오른쪽을 클릭하고 `Copy as cURL`을 선택합니다. 명령을 붙여넣고 끝에 `-o bulldozer.zip`을 추가합니다.

![1_vDm7uqS3KMjnb8aTEPMm5w](https://user-images.githubusercontent.com/80996046/142400899-080f15df-117a-4a65-b6a1-3bc455d7558d.png)

주피터 트릭[[21:39]](https://www.youtube.com/watch?v=CzdWqFTmn0Y&t=1299s) — 웹 기반 터미널을 다음과 같이 열 수도 있습니다 :

![1__bhK1mz0ROnMZrwxe4huDQ](https://user-images.githubusercontent.com/80996046/142401184-2a284b28-beaf-4aad-82d3-0caaab3c2b22.png)

이 대회의 목표는 2011년 말까지의 데이터가 담긴 훈련 데이터 셋을 이용하여 불도저 판매 가격을 예측하는 것입니다.


#### 데이터 알아보기

* **구조적 데이터(Structured data):** 식별자, 날짜, 크기 등 다양한 유형의 항목을 나타내는 컬럼입니다.
* **비구조적 데이터(Unstructured data):** 이미지

`pandas`는 `pd'로 import된 구조적 데이터로 작업할 때 가장 중요한 라이브러리입니다. <br><br>

``` 
df_raw = pd.read_csv(f'{PATH}Train.csv', low_memory=False, 
                     parse_dates=["saledate"])
``` 

* `parse_dates`는 해당 날짜를 포함하는 컬럼의 목록을 뜻합니다.
* `low_memory=False`는 타입을 결정하기 위해 파일을 더 읽어오도록 합니다.
<br>

``` 
def display_all(df):
    with pd.option_context("display.max_rows", 1000): 
        with pd.option_context("display.max_columns", 1000): 
            display(df)

display_all(df_raw.tail().transpose())
```

주피터 노트북에서 변수 이름을 입력하고 `ctrl+enter` 키를 누르면 데이터 프레임, 비디오, HTML등 그것이 무언이든지 간에 그것을 보여줄 방법을 찾아낼 것 입니다[[32:13]](https://www.youtube.com/watch?v=CzdWqFTmn0Y&t=1933s). 

![1_ZzaVXSfj0SCERQUCnQljpw](https://user-images.githubusercontent.com/80996046/142400486-7ba7417c-92d8-4d59-8216-f5162ddebc50.png)

우리가 예측하고자 하는 변수를 종속 변수라고 하며 이 경우 종속 변수는 `SalePrice`입니다.

**질문** : 과적합(overfit) 위험이 있기 때문에 데이터를 절대로 봐서는 안됩니까?[[33:08]](https://www.youtube.com/watch?v=CzdWqFTmn0Y&t=1988s) 적어도 우리가 데이터를 잘 가져왔다는 것을 알고 싶지만, 너무 많은 추정을 하고 싶지 않기에 이 부분을 연구하지 않는 경향이 있습니다. 많은 책들이 먼저 탐색적 데이터 분석(EDA)을 하라고 합니다. 오늘은 탐색적 데이터 분석 중심의 머신 러닝을 배우겠습니다.


***
## 프로젝트의 목적 — 평가[[34:06]](https://www.youtube.com/watch?t=34m6s&v=CzdWqFTmn0Y&feature=youtu.be)

평균 제곱 로그 오차. 로그를 사용하는 이유는 일반적으로 $10가 누락되는 것보다 10%가 누락되는 것에 더 신경쓰기 때문입니다. 그래서 만약 $1000,000 짜리 물건을 $100,000 만큼 할인하거나 $10,000 짜리 물건을 $1,000 만큼 할인한다면 우리는 같은 할인 규모(10%)의 문제를 고려해야 합니다.

``` 
df_raw.SalePrice = np.log(df_raw.SalePrice)
``` 
* `np` - numpy를 사용하면 배열, 행렬, 벡터, 고차원 텐서를 파이썬 변수처럼 처리할 수 있습니다.

***
## 랜덤포레스트란 무엇인가[[36:37]](https://www.youtube.com/watch?t=36m37s&v=CzdWqFTmn0Y&feature=youtu.be)

랜덤포레스트는 가장 보편적인 머신 러닝 기법입니다.

* 범주형 변수(분류)와 연속형 변수(회귀) 모두 예측할 수 있습니다. 
* 픽셀, 우편번호, 수익 등 어떤 종류의 컬럼도 예측할 수 있습니다.
* 과적합(overfit)이 심하지 않으며 오버피팅을 멈추는 것이 쉽습니다.
* 별도의 검증 데이터가 필요하지 않습니다. 데이터셋이 하나만 있어도 일반화가 잘 됩니다.
* 통계적 추정이 거의 없습니다. 데이터가 정규 분포를 따르거나 선형적 관계이라고 추정하지 않습니다.
* 피처 엔지니어링이 많이 필요하지 않습니다. 데이터를 로그로 변환하거나 상호 작용할 필요가 없습니다.



# fast.ai 관련, 영문 글들을 번역하고 관리하기 위한 저장소 입니다.

## 기여 방식

1. README에 나열된 목록에서 "미착수" 상태인것 중 번역을 희망하는 글에 대하여 "착수"로 변경합니다.
   - 웹브라우져상에서 직접적으로 Pull Request를 보내기를 희망하시는 분은 아래 스크린샷 처럼, 우측의 연필모양의 아이콘을 클릭해서 파일내용의 수정이 가능합니다.

![edit](./resources/images/edit.png)

2. 1번 항목에서 README 파일의 수정이 완료되면, 아래 스크린샷 처럼 화면 하단에 변경사항을 Commit 하기위한 양식이 있습니다. 여기서, 타이틀 및 코멘트의 작성을 하고, 옵션 버튼의 두 번째를 선택하여 커밋이 새로운 브랜치에서 이뤄지도록 합니다. "Propose file change" 버튼을 클릭합니다.

![commit_newbranch](./resources/images/commit_newbranch.png)

3.  Pull Request에서 deep-diver 계정 사용자를 반드시 리뷰어로 등록해 주시고, 이후 Pull Request가 수리될 때 까지 리뷰과정을 거치게 됩니다. 

4. 리뷰가 완료되면, 번역해주신 내용이 master 브랜치로 merge되어 등재됩니다. 등재된 글에 대하여 README 파일의 링크 추가 및 상태를 "착수" => "완료"로 변경에 대한 Pull Request도 보내주시기 바랍니다. (만약 이 과정을 생략하면, 일정시간이 지난 후 관리자가 일괄적으로 업데이트할 것입니다)

**기타사항**
- README에 나열되지 않은 글인데, 목록에 포함시키고 싶다 하시는 글이 있으시면 README에 내용을 추가한 후 PR 주시기 바랍니다.
- 마찬가지로, README에 나열되지 않은 카테고리에 대해서도, 필요하다고 생각되는게 있으시면 내용 추가 후 PR 주시기 바랍니다.
- 번역되는 컨텐츠는 Markdown 으로 작성되는 것을 원칙으로 하고, 각 카테고리별 폴더가 존재합니다.
  - 각 폴더에 번역하고자 하시는 글에 대한 Markdown 파일을 작성하셔서 PR 주시기 바랍니다.
  - 본 저장소에 Markdown을 남기는 것을 권장하지만, 개인 블로그에 글을 남기는것을 선호하실 수도 있습니다. 이 경우에는 README 파일의 "번역 링크" 란에, 개인 블로그 주소를 기입해 주시기 바랍니다.

## 목차

- [fast.ai 코스 강의노트](#fastai-course-note)
- [fast.ai가 사용된 프로젝트 소개](#fastai-projects)
- [fast.ai 관련 일반/소식](#fastai-common-news)
- [fast.ai 사용 환경 관련](#fastai-environments)
- [머신러닝/딥러닝 일반](#ml-dl-common)
- [유용한 툴](#useful-tools)
- [기타](#others)
- [fast.ai 라이브러리 튜토리얼](#fastai-library-tutorials)


## fast.ai 코스 강의노트 <span id="fastai-course-note"></span>

| 현황   | 원글                                                                                                                             | 번역글 |
| ------ | -------------------------------------------------------------------------------------------------------------------------------- | ------ |
| **완료** | [Fastai v0.7 install issues thread + 경험담](https://forums.fast.ai/t/fastai-v0-7-install-issues-thread/24652)                     | [강의노트 실행을 위한 환경 설정](https://github.com/jehyunlee/texts/blob/master/notes_Hiromi_Suenaga/00_setting.md)   |
| **완료** | [Introduction to Random Forest](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-1-84a1dc2b5236)                     | [랜덤포레스트 소개](https://github.com/SuBin-Park1113/translate/blob/main/Introduction%20to%20Randome%20Forest.md)   |
| 미착수 | [Random Forest Deep Dive](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-2-d9aebd7dd0b0)                           | 미정   |
| 미착수 | [Performance, Validation, and Model Interpretation](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-3-fa4065d8cb1e) | 미정   |
| 미착수 | [Feature Importance. Tree Interpreter](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-4-a536f333b20d)              | 미정   |
| 미착수 | [Extrapolation and RF from Scratch](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-5-df45f0c99618)                 | 미정   |
| 미착수 | [Data Products and Live Coding](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-6-14bbb8180d49)                     | 미정   |
| 미착수 | [RF from Scratch and Gradient Descent](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-7-69c50bc5e9af)              | 미정   |
| 미착수 | [Gradient Descent and Logistic Regression](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-8-fa1a87064a53)          | 미정   |
| 미착수 | [Regularization, Learning Rates and NLP](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-9-689bbc828fd2)            | 미정   |
| 미착수 | [More NLP and Columnar Data](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-10-6ff502b2db45)                       | 미정   |
| 미착수 | [Embeddings](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-11-7564c3c18bbb)                                       | 미정   |
| 미착수 | [Complete Rossmann, Ethical Issues](https://medium.com/@hiromi_suenaga/machine-learning-1-lesson-12-6c2512e005a3)                | 미정   |
| 미착수 | [new fast.ai course: A Code-First Introduction to Natural Language Processing](https://www.fast.ai/2019/07/08/fastai-nlp/) | 미정  |
| 미착수 | [10 New Things I Learnt from fast.ai v3](https://towardsdatascience.com/10-new-things-i-learnt-from-fast-ai-v3-4d79c1f07e33) | 미정 |


## fast.ai가 사용된 프로젝트 소개 <span id="fastai-projects"></span>
| 현황   | 원글                                                                                                                             | 번역글 |
| ------ | -------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 미착수 | [I Trained a Neural Network on Pet Adoption Photos, and It Was A Little Sad But Mostly Cute.](https://medium.com/@gdoteof/i-trained-a-neural-network-on-pet-adoption-photos-and-this-is-what-happened-21fb78202431) | 미정 |
| 미착수 | [“Microsoft Malware Prediction” and it’s 9 million machines](https://www.linkedin.com/pulse/microsoft-malware-prediction-its-9-million-machines-james-dietle/) | 미정  |
| 미착수 | [(1/2) Fastai, the new radiology tool](https://medium.com/@pierre_guillou/fastai-the-new-radiology-tool-76f02c1e25bf) | 미정  |
| 미착수 | [(2/2) Fastai, the new radiology tool](https://medium.com/@pierre_guillou/2-2-fastai-the-new-radiology-tool-9f0b7db7bf91) | 미정  |
| 미착수 | [How to Quickly Deploy a Computer Vision App](https://towardsdatascience.com/quickly-train-and-deploy-an-ai-computer-vision-app-d34ffa21fdd) | 미정 |
| 미착수 | [Implementing SPADE using fastai](https://towardsdatascience.com/implementing-spade-using-fastai-6ad86b94030a) | 미정 |


## fast.ai 관련 일반/소식 <span id="fastai-common-news"></span>

| 현황   | 원글                                                                                                                             | 번역글 |
| ------ | -------------------------------------------------------------------------------------------------------------------------------- | ------ |
| **착수** | [High Performance Numeric Programming with Swift: Explorations and Reflections](https://www.fast.ai/2019/01/10/swift-numerics/) | 미정 |
| **완료** | [fast.ai Embracing Swift for Deep Learning](https://www.fast.ai/2019/03/06/fastai-swift/) | [딥러닝에 Swift를 도입하는 fast.ai](https://github.com/fast-ai-kr/ko-translation/blob/master/fastai-common/fastai-swift.md)  |
| 미착수 | [C++11, random distributions, and Swift](https://www.fast.ai/2019/01/13/swift-random/) | 미정  |
| 미착수 | [The new fast.ai research datasets collection, on AWS Open Data](https://www.fast.ai/2018/10/16/aws-datasets/) | 미정 |
| 미착수 | [fastai v1 for PyTorch: Fast and accurate neural nets using modern best practices](https://www.fast.ai/2018/10/02/fastai-ai/) | 미정 |
| 미착수 | [Now anyone can train Imagenet in 18 minutes](https://www.fast.ai/2018/08/10/fastai-diu-imagenet/) | 미정 |
| 미착수 | [Training Imagenet in 3 hours for $25; and CIFAR10 for $0.26](https://www.fast.ai/2018/04/30/dawnbench-fastai/) | 미정 |
| 미착수 | [What do machine learning practitioners actually do?](https://www.fast.ai/2018/07/12/auto-ml-1/) | 미정 |
| 미착수 | [An Opinionated Introduction to AutoML and Neural Architecture Search](https://www.fast.ai/2018/07/16/auto-ml2/) | 미정 | 
| 미착수 | [Google's AutoML: Cutting Through the Hype](https://www.fast.ai/2018/07/23/auto-ml-3/) | 미정 |


## fast.ai 사용 환경 관련 <span id="fastai-environments"></span>

| 현황   | 원글                                                                                                                             | 번역글 |
| ------ | -------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 미착수 | [Salamander 설정](https://course.fast.ai/start_salamander.html) | 미정 |
| 미착수 | [Salamander 작업재개](https://course.fast.ai/update_salamander.html) | 미정 |
| 미착수 | [Gradient 설정](https://course.fast.ai/start_gradient.html) | 미정 |
| 미착수 | [Gradient 작업재개](https://course.fast.ai/update_gradient.html) | 미정 |
| 미착수 | [Floydhub 설정](https://course.fast.ai/start_floydhub.html) | 미정 |
| 미착수 | [Floydhub 작업재개](https://course.fast.ai/update_floydhub.html) | 미정 |
| 미착수 | [Cretle.ai 설정](https://course.fast.ai/start_crestle.html) | 미정 |
| 미착수 | [Cretle.ai 작업재개](https://course.fast.ai/update_crestle.html) | 미정 |
| **완료** | [Kaggle 설정](https://course.fast.ai/start_kaggle.html) | [Kaggle 설정](./fastai-env/kaggle.md) |
| **완료** | [Kaggle 작업재개](https://course.fast.ai/update_kaggle.html) | [Kaggle 작업재개](./fastai-env/update_kaggle.md) |
| 미착수 | [easyaiforum.cn 설정](https://course.fast.ai/start_easyaiforum.html) | 미정 |
| 미착수 | [easyaiforum.cn 작업재개](https://course.fast.ai/update_easyaiforum.html) | 미정 |
| 미착수 | [GCP 설정](https://course.fast.ai/start_gcp.html) | 미정 |
| 미착수 | [GCP 작업재개](https://course.fast.ai/update_gcp.html) | 미정 |
| 미착수 | [Azure 설정](https://course.fast.ai/start_azure.html) | 미정 |
| 미착수 | [Azure 작업재개](https://course.fast.ai/update_azure.html) | 미정 |
| 미착수 | [Google Colab 설정](https://course.fast.ai/start_colab.html) | 미정 |
| 미착수 | [Google Colab 작업재개](https://course.fast.ai/update_colab.html) | 미정 |
| **완료** | [SageMaker 설정](https://course.fast.ai/start_sagemaker.html) | [SageMaker 설정](./fastai-env/sagemaker.md) | 
| 미착수 | [SageMaker 작업재개](https://course.fast.ai/update_sagemaker.html) | 미정 |
| 미착수 | [SageMaker 배포](https://course.fast.ai/deployment_amzn_sagemaker.html) | 미정 |
| **완료** | [AWS EC2 설정](https://course.fast.ai/start_aws.html) | [AWS EC2 설정](./fastai-env/AWS_EC2_SETUP.md) |
| **완료** | [AWS EC2 작업재개](https://course.fast.ai/update_aws.html) | [AWS EC2 작업재개](./fastai-env/AWS_EC2_ReturnToWork.md) |
| **완료** | [Render 배포](https://course.fast.ai/deployment_render.html) | [Render 배포](./fastai-env/DeployingOnRender.md) |
| **완료** | [Google App Engine 배포](https://course.fast.ai/deployment_google_app_engine.html) | [Google App Engine에서 배포 하기](https://github.com/fast-ai-kr/ko-translation/blob/master/fastai-env/Deploying%20on%20Google%20App%20Engine.md) | 
| **완료** | [AWS Lambda 배포](https://course.fast.ai/deployment_aws_lambda.html) | [AWS Lambda 배포](https://github.com/fast-ai-kr/ko-translation/blob/master/fastai-env/Deploying_on_AWS_Lambda.md) | 
| **완료** | [AWS BeanStalk 배포](https://course.fast.ai/deployment_aws_beanstalk.html) | [AWS BeanStalk 배포](https://github.com/fast-ai-kr/ko-translation/blob/master/fastai-env/Deploying_on_AWS_BeanStalk.md) | 
| 미착수 | [Azure Function 배포](https://course.fast.ai/deployment_azure_functions.html) | 미정 |


## 머신러닝/딥러닝 일반 <span id="ml-dl-common"></span>

| 현황 | 원글                                                                                                                                                                    | 번역글                                                                                                                                                     |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **완료** | [Understanding Fastai's fit_one_cycle method](https://iconof.com/1cycle-learning-rate-policy/)                                                                          | [Fast.ai의 fit_one_cycle method 이해하기](https://github.com/jehyunlee/texts/blob/master/1cycle-learning-rate-policy/text.md)                              |
| **완료** | [Estimating an Optimal Learning Rate For a Deep Neural Network](https://towardsdatascience.com/estimating-optimal-learning-rate-for-a-deep-neural-network-ce32f2556ce0) | [심층신경망에 맞는 최적 학습률 평가](https://github.com/jehyunlee/texts/blob/master/estimating_an_optimal_learning_rate_for_a_deep_neural_network/text.md) |


## 유용한 툴 <span id="useful-tools"></span>

| 현황   | 원글                                                                                                     | 번역글 |
| ------ | -------------------------------------------------------------------------------------------------------- | ------ |
| **완료** | [gi2ds - Google Image Search 2 Dataset](https://github.com/toffebjorkskog/ml-tools/blob/master/gi2ds.md) | [gi2ds - Google Image Search 2 Dataset](https://github.com/fast-ai-kr/ko-translation/blob/master/tools/gi2ds.md)   |
| **완료** | [fastec2: AWS computer management for regular folks](https://www.fast.ai/2019/02/15/fastec2/) | [fastec2: 평범한 사람들을 위한 AWS 컴퓨터 관리](https://github.com/fast-ai-kr/ko-translation/blob/master/tools/fastec2.md)   |
| **완료** | [fastec2 script: Running and monitoring long-running tasks](https://www.fast.ai/2019/02/15/fastec2-script/) | [fastec2 script: 오랫동안-수행되는 작업을 실행하고 모니터링 하기](https://github.com/fast-ai-kr/ko-translation/blob/master/tools/fastec2-script.md)   |


## 기타 <span id="others"></span>

| 현황   | 원글                                                                                                     | 번역글 |
| ------ | -------------------------------------------------------------------------------------------------------- | ------ |
| **완료** | [Advice on building a machine learning career and reading research papers by Prof. Andrew Ng](https://blog.usejournal.com/advice-on-building-a-machine-learning-career-and-reading-research-papers-by-prof-andrew-ng-f90ac99a0182) | [논문 읽기와 ML/DL 커리어 경력에 대한 조언 by 앤드류 응](https://media-ai.tistory.com/7) |
| **완료** | [AI researchers allege that machine learning is alchemy](https://www.sciencemag.org/news/2018/05/ai-researchers-allege-machine-learning-alchemy) | [AI 연구원, 머신러닝이 연금술에 불과하다고 역설](https://github.com/jehyunlee/texts/blob/master/AI_researchers_allege_that_machine_learning_is_alchemy/text.md) |
| 착수 | [Advice for Better Blog Posts](https://www.fast.ai/2019/05/13/blogging-advice/) | 미정   |
| **완료** | [What You Need to Know Before Considering a PhD](https://www.fast.ai/2018/08/27/grad-school/) | [여러분이 박사를 고려하기 전에 알아야 할 것들](https://github.com/fast-ai-kr/ko-translation/blob/master/fastai-etc/What%20You%20Need%20to%20Know%20Before%20Considering%20a%20PhD.md) |
| **완료** | [AI Ethics Resources](https://www.fast.ai/2018/09/24/ai-ethics-resources/) | [AI 윤리 리소스 모음집](https://github.com/fast-ai-kr/ko-translation/blob/master/fastai-etc/AI%20Ethics%20Resources.md) |
| 미착수 | [One year of deep learning](https://www.fast.ai/2019/01/02/one-year-of-deep-learning/) | 미정 | 
| **완료** | [Five Trends to Avoid When Founding a Startup](https://www.fast.ai/2018/01/08/startups/) | [스타트업을 시작할때 피해야 할 5가지 흐름](https://jongjinchoi.com/2018/01/five-trends-to-avoid-when-founding-a-startup/) |
| 미착수 | [A Discussion about Accessibility in AI at Stanford](https://www.fast.ai/2018/04/10/stanford-salon/) | 미착수 |


## fast.ai 라이브러리 튜토리얼 <span id="fastai-library-tutorials"></span>

| 현황   | 원글                                                                                                     | 번역글 |
| ------ | -------------------------------------------------------------------------------------------------------- | ------ |
| 완료 | [Using the fastai library in computer vision.](https://docs.fast.ai/tutorial.vision.html) | [컴퓨터 비전에 fastai 라이브러리 사용하기](https://github.com/chkang13/fastai-kr/blob/f7c69b5959a3ea2c60678540b3e8863712198679/COMPUTER_VISION.md) |
| 미착수 | [How to fine-tune a language model and train a classifier](https://docs.fast.ai/tutorial.text.html) | 미착수 |
| 미착수 | [How to use the tabular application in fastai](https://docs.fast.ai/tutorial.tabular.html) | 미착수 |
| 미착수 | [Using the fastai library for collaborative filtering.](https://docs.fast.ai/tutorial.collab.html) | 미착수 |


