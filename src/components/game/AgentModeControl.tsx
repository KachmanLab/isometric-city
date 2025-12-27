'use client';

import React, { useEffect } from 'react';
import { Button } from '@/components/ui/button';
import { Slider } from '@/components/ui/slider';
import { useAgentMode } from '@/hooks/useAgentMode';
import { GameState, Tool } from '@/types/game';

interface AgentModeControlProps {
  getState: () => GameState;
  placeAtTile: (x: number, y: number) => void;
  setTool: (tool: Tool) => void;
}

export function AgentModeControl({ getState, placeAtTile, setTool }: AgentModeControlProps) {
  const {
    isAgentMode,
    isAgentConnected,
    agentStatus,
    actionDelay,
    setActionDelay,
    checkAgentConnection,
    startAgentMode,
    stopAgentMode,
  } = useAgentMode();

  useEffect(() => {
    checkAgentConnection();
  }, [checkAgentConnection]);

  const handleToggleAgent = async () => {
    if (isAgentMode) {
      stopAgentMode();
    } else {
      const success = await startAgentMode(getState, placeAtTile, setTool);
      if (!success) {
        alert('Failed to start agent mode. Make sure the agent server is running:\n\npython gym/agent_server.py --model ./models/your_model');
      }
    }
  };

  return (
    <div className="flex flex-col gap-2 p-2 bg-slate-800 rounded-lg border border-slate-700">
      <div className="flex items-center gap-2">
        <div className="flex-1">
          <div className="text-xs font-semibold text-slate-300">AI Agent Mode</div>
          <div className="text-xs text-slate-400">{agentStatus}</div>
        </div>
        <Button
          onClick={handleToggleAgent}
          disabled={!isAgentConnected && !isAgentMode}
          variant={isAgentMode ? 'destructive' : 'default'}
          size="sm"
        >
          {isAgentMode ? 'Stop Agent' : 'Start Agent'}
        </Button>
      </div>

      {isAgentMode && (
        <div className="space-y-1">
          <div className="flex justify-between text-xs text-slate-400">
            <span>Action Delay</span>
            <span>{actionDelay}ms</span>
          </div>
          <Slider
            value={[actionDelay]}
            onValueChange={(values) => setActionDelay(values[0])}
            min={100}
            max={2000}
            step={100}
            className="w-full"
          />
        </div>
      )}

      {!isAgentConnected && !isAgentMode && (
        <div className="text-xs text-amber-400 bg-amber-900/20 p-2 rounded">
          Start the agent server:
          <code className="block mt-1 text-xs bg-slate-900 p-1 rounded">
            python gym/agent_server.py --model ./models/your_model
          </code>
        </div>
      )}
    </div>
  );
}
