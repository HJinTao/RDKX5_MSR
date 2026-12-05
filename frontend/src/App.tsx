import { InspectorPanel } from "./components/InspectorPanel";
import { TopHeader } from "./components/TopHeader";
import { VisionMirrorStage } from "./components/VisionMirrorStage";
import { useWellnessStream } from "./hooks/useWellnessStream";

export function App() {
  const {
    snapshot,
    connection,
    report,
    reportLoading,
    reportError,
    recalibrating,
    sourceSwitching,
    sourceNotice,
    dismissSourceNotice,
    generateReport,
    recalibrateBaseline,
    switchInputMode,
    switchScenario,
    toggleTts,
    speakAdviceNow,
  } = useWellnessStream();

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-surface)] lg:h-screen lg:overflow-hidden">
      <TopHeader
        snapshot={snapshot}
        connection={connection}
        recalibrating={recalibrating}
        sourceSwitching={sourceSwitching}
        onRecalibrate={() => void recalibrateBaseline()}
        onSwitchInputMode={(mode) => void switchInputMode(mode)}
        onToggleTts={() => void toggleTts()}
      />

      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(0,1.45fr)_minmax(380px,1fr)]">
        <VisionMirrorStage
          snapshot={snapshot}
          sourceNotice={sourceNotice}
          onDismissNotice={dismissSourceNotice}
          onSwitchScenario={(sc) => void switchScenario(sc)}
          onSelectVideo={(vid) => void switchInputMode("video", vid)}
        />
        <InspectorPanel
          snapshot={snapshot}
          report={report}
          reportLoading={reportLoading}
          reportError={reportError}
          onGenerateReport={() => void generateReport()}
          onSpeakAdvice={() => void speakAdviceNow()}
        />
      </main>
    </div>
  );
}

export default App;
